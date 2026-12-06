import argparse
import hashlib
import json
import os
import re
import sqlite3
import shutil
import tempfile
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from contextlib import contextmanager
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from pipeline import STATE_FILE, file_hash, find_audio_files, hash_from_filename, load_state, status_for_file
from pipeline_config import ConfigError, load_config, source_registry_path

ROOT = Path(__file__).resolve().parent
SCHEMA = """
CREATE TABLE IF NOT EXISTS notes(
 id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, source TEXT, title TEXT NOT NULL,
 markdown TEXT NOT NULL, disk_hash TEXT NOT NULL, updated TEXT NOT NULL, recorded_date TEXT);
CREATE TABLE IF NOT EXISTS jobs(
 id TEXT PRIMARY KEY, status TEXT NOT NULL, total INTEGER NOT NULL,
 done INTEGER NOT NULL DEFAULT 0, failed INTEGER NOT NULL DEFAULT 0,
 current TEXT, created TEXT NOT NULL, updated TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS items(
 job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
 n INTEGER NOT NULL, source TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
 log TEXT, PRIMARY KEY(job_id,n));
CREATE VIRTUAL TABLE IF NOT EXISTS notes_search USING fts5(title, source, markdown);
"""

def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def inside(path, parent):
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except (ValueError, OSError):
        return False

def title_of(md, fallback):
    body = md.split("---", 2)[-1] if md.startswith("---") else md
    match = re.search(r"(?m)^#\s+(.+?)\s*$", body)
    return match.group(1).strip() if match else fallback

def source_of(md):
    match = re.search(r'(?m)^source_file:\s*["\']?(.*?)["\']?\s*$', md)
    return match.group(1).strip() if match else ""


def recording_date(markdown, path):
    path = Path(path)
    frontmatter = ""
    if markdown.startswith("---"):
        parts = markdown.split("---", 2)
        if len(parts) == 3:
            frontmatter = parts[1]
    match = re.search(r"(?m)^date:\s*['\"]?(\d{4}-\d{2}-\d{2})", frontmatter)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y-%m-%d").date().isoformat(), "note"
        except ValueError:
            pass
    match = re.search(r"(?<!\d)(20\d{2})[-_](\d{2})[-_](\d{2})(?!\d)", path.name)
    if match:
        try:
            return datetime.strptime("-".join(match.groups()), "%Y-%m-%d").date().isoformat(), "filename"
        except ValueError:
            pass
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).date().isoformat(), "file_mtime"
    except OSError:
        return None, "unknown"

def fts_query(query):
    words = re.findall(r"[\w-]+", query, flags=re.UNICODE)[:12]
    return " AND ".join('"' + word + '"*' for word in words)

def create_app(config_file):
    cfg = load_config(config_file)
    source_dirs = [Path(value).resolve() for value in cfg["source_dirs"]]
    source_dir = source_dirs[0]
    configured_source_dirs = {Path(value).resolve() for value in cfg.get("configured_source_dirs", cfg["source_dirs"])}
    managed_source_dirs = {Path(value).resolve() for value in cfg.get("managed_source_dirs", [])}
    source_registry = source_registry_path(config_file)
    sources_guard = threading.RLock()
    vault = Path(cfg["obsidian_dir"]).resolve()
    notes_dir = vault / "transcripts"
    dbfile = ROOT / "data" / "audio-pipeline.sqlite3"
    dbfile.parent.mkdir(parents=True, exist_ok=True)
    (dbfile.parent / "backups").mkdir(parents=True, exist_ok=True)
    app = Flask(__name__, static_folder=None)
    max_upload_bytes = 8 * 1024 ** 3
    reserve_free_bytes = 2 * 1024 ** 3
    app.config["MAX_CONTENT_LENGTH"] = max_upload_bytes + 16 * 1024 * 1024
    app.config.update(CONFIG=str(Path(config_file).resolve()), SOURCE=source_dir,
                      VAULT=vault, NOTES=notes_dir, DB=dbfile)
    guard = threading.Lock()
    upload_guard = threading.Lock()
    reprocess_start_guard = threading.Lock()
    worker_running = {"value": False}
    worker_pids = set()

    def source_snapshot():
        with sources_guard:
            return list(source_dirs), set(managed_source_dirs)

    def all_audio_files():
        roots, _ = source_snapshot()
        extensions = [x.lower() for x in cfg["audio_extensions"]]
        return sorted({path for root in roots for path in find_audio_files(root, extensions)},
                      key=lambda path: str(path).casefold())

    def source_for_path(path):
        resolved = Path(path).resolve()
        roots, _ = source_snapshot()
        return next(((index, root) for index, root in enumerate(roots)
                     if inside(resolved, root)), (None, None))

    def source_rows():
        roots, managed = source_snapshot()
        return [{"id": i, "label": root.name or str(root), "path": str(root),
                 "managed": root in managed} for i, root in enumerate(roots)]

    def source_changes_blocked():
        if external_worker() or upload_guard.locked():
            return True
        with db() as con:
            return con.execute("SELECT 1 FROM jobs WHERE status IN ('queued','running') LIMIT 1").fetchone() is not None

    def save_managed_sources(paths):
        source_registry.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=".audio-sources-", suffix=".tmp", dir=source_registry.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as temp:
                json.dump([str(path) for path in paths], temp, ensure_ascii=False, indent=2)
                temp.write("\n")
                temp.flush()
                os.fsync(temp.fileno())
            os.replace(temp_name, source_registry)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    @contextmanager
    def db():
        con = sqlite3.connect(dbfile, timeout=30)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("PRAGMA busy_timeout=30000")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    with db() as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(SCHEMA)
        columns = {row["name"] for row in con.execute("PRAGMA table_info(notes)")}
        if "recorded_date" not in columns:
            con.execute("ALTER TABLE notes ADD COLUMN recorded_date TEXT")
        for row in con.execute("SELECT id,path,markdown,recorded_date FROM notes WHERE recorded_date IS NULL").fetchall():
            recorded_date, _ = recording_date(row["markdown"], row["path"])
            con.execute("UPDATE notes SET recorded_date=? WHERE id=?", (recorded_date, row["id"]))
        con.execute("PRAGMA user_version=2")
        con.execute("UPDATE jobs SET status='interrupted',updated=? WHERE status='running'", (stamp(),))

    def external_worker():
        try:
            lines = subprocess.run(["ps", "-eo", "pid=,etime=,args="], capture_output=True,
                                   text=True, timeout=3).stdout.splitlines()
        except (OSError, subprocess.TimeoutExpired):
            return None
        for line in lines:
            m = re.match(r"\s*(\d+)\s+(\S+)\s+(.+)", line)
            if not m:
                continue
            pid, elapsed, cmdline = int(m[1]), m[2], m[3]
            if pid in worker_pids or pid == os.getpid():
                continue
            if ("worker.py" in cmdline and "/data/reprocess-" in cmdline) or "pipeline.py" in cmdline:
                return {"pid": pid, "elapsed": elapsed}
        return None

    def index_note(path):
        path = Path(path).resolve()
        if not inside(path, notes_dir) or path.suffix.lower() != ".md" or not path.is_file():
            return False
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return False
        digest = sha(text)
        title = title_of(text, path.stem)
        source = source_of(text)
        recorded_date, _ = recording_date(text, path)
        with db() as con:
            row = con.execute("SELECT id FROM notes WHERE path=?", (str(path),)).fetchone()
            if row:
                note_id = row["id"]
                con.execute("DELETE FROM notes_search WHERE rowid=?", (note_id,))
                con.execute("UPDATE notes SET source=?,title=?,markdown=?,disk_hash=?,updated=?,recorded_date=? WHERE id=?",
                            (source, title, text, digest, stamp(), recorded_date, note_id))
            else:
                note_id = con.execute(
                    "INSERT INTO notes(path,source,title,markdown,disk_hash,updated,recorded_date) VALUES(?,?,?,?,?,?,?)",
                    (str(path), source, title, text, digest, stamp(), recorded_date)).lastrowid
            con.execute("INSERT INTO notes_search(rowid,title,source,markdown) VALUES(?,?,?,?)",
                        (note_id, title, source, text))
        return True

    def import_created_note(digest):
        for path in notes_dir.glob("*.md"):
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            if 'sha256: "' + digest + '"' in text:
                return index_note(path)
        return False

    def current_external_queues():
        state_files = sorted(
            (ROOT / "data").glob("reprocess-*/state.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        try:
            process_lines = subprocess.run(
                ["ps", "-eo", "args="], capture_output=True, text=True, timeout=3
            ).stdout.splitlines()
        except (OSError, subprocess.TimeoutExpired):
            process_lines = []

        running_runs, prepared_runs, stale_runs, finished_runs = [], [], [], []
        accepted = {"running", "prepared", "completed",
                    "completed_with_errors", "completed_with_manual_review"}
        for state_path in state_files:
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                manifest = json.loads(
                    state_path.with_name("manifest.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                continue
            status = state.get("status", "unknown")
            if status not in accepted:
                continue
            worker_marker = str(Path("data") / state_path.parent.name / "worker.py")
            generic_worker = str(Path("scripts") / "reprocess_batch_worker.py")
            run_marker = str(Path("data") / state_path.parent.name)
            worker_active = any(
                worker_marker in line or (generic_worker in line and run_marker in line)
                for line in process_lines
            )
            record = (state_path, state, manifest, worker_active)
            if status.startswith("completed"):
                finished_runs.append(record)
            elif status == "prepared":
                prepared_runs.append(record)
            elif worker_active:
                running_runs.append(record)
            else:
                stale_runs.append(record)

        runs = (running_runs[:5] + prepared_runs[:3] + stale_runs[:2])
        if not runs:
            runs = finished_runs[:1]

        with db() as con:
            note_paths = {
                str(Path(row["path"]).resolve()): row["id"]
                for row in con.execute("SELECT id,path FROM notes")
            }

        result = []
        for state_path, state, manifest, worker_active in runs:
            raw_status = state.get("status", "unknown")
            display_status = "stale" if raw_status == "running" and not worker_active else raw_status
            completed = set(state.get("completed", []))
            failures = state.get("failed", {})
            if not isinstance(failures, dict):
                failures = {}
            current = state.get("current")
            items = []
            for entry in manifest.get("notes", []):
                note_path = str(entry.get("note", ""))
                normalized = str(Path(note_path).resolve()) if note_path else ""
                if note_path in completed:
                    item_status = "completed"
                elif note_path in failures:
                    item_status = "failed"
                elif note_path == current and worker_active:
                    item_status = "current"
                else:
                    item_status = "pending"
                items.append({
                    "name": Path(note_path).name if note_path else "Без имени",
                    "source_name": Path(str(entry.get("source", ""))).name,
                    "status": item_status,
                    "note_id": note_paths.get(normalized),
                    "sequence": entry.get("sequence"),
                })

            selected = int(state.get("selected", manifest.get("count", len(items))) or len(items))
            result.append({
                "id": state_path.parent.name,
                "external": True,
                "status": display_status,
                "state_status": raw_status,
                "worker_active": worker_active,
                "preset": state.get("preset") or manifest.get("preset", ""),
                "selected": selected,
                "completed": len(completed),
                "transcribed": len(state.get("transcribed", [])),
                "empty": len(state.get("empty_transcript", [])),
                "failed": len(failures),
                "pending": max(0, selected - len(completed) - len(failures)),
                "current": Path(current).name if current and worker_active else None,
                "current_status": state.get("current_status", "") if worker_active else "",
                "updated": state.get("last_updated", ""),
                "items": items,
            })
        return result

    def start_worker():
        with guard:
            if worker_running["value"]:
                return
            worker_running["value"] = True
        threading.Thread(target=work, daemon=True, name="audio-ui-queue").start()

    def work():
        try:
            while True:
                if external_worker():
                    time.sleep(8)
                    continue
                with db() as con:
                    row = con.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
                    if not row:
                        return
                    job_id = row["id"]
                    con.execute("UPDATE jobs SET status='running',updated=? WHERE id=?", (stamp(), job_id))
                while True:
                    with db() as con:
                        item = con.execute("SELECT n,source FROM items WHERE job_id=? AND status='queued' ORDER BY n LIMIT 1",
                                           (job_id,)).fetchone()
                        if not item:
                            failed = con.execute("SELECT SUM(status='failed') FROM items WHERE job_id=?", (job_id,)).fetchone()[0] or 0
                            con.execute("UPDATE jobs SET status=?,failed=?,current=NULL,updated=? WHERE id=?",
                                        ("completed_with_errors" if failed else "completed", failed, stamp(), job_id))
                            break
                        path = Path(item["source"])
                        con.execute("UPDATE items SET status='running' WHERE job_id=? AND n=?", (job_id, item["n"]))
                        con.execute("UPDATE jobs SET current=?,updated=? WHERE id=?", (path.name, stamp(), job_id))
                    ok, output = False, ""
                    try:
                        if not path.is_file() or source_for_path(path)[0] is None:
                            raise ValueError("Файл отсутствует или находится вне настроенных источников аудио.")
                        digest = file_hash(path)
                        proc = subprocess.Popen(
                            [sys.executable, str(ROOT / "pipeline.py"), "--config",
                             app.config["CONFIG"], "--include", str(path)],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
                        worker_pids.add(proc.pid)
                        lines = []
                        for line in proc.stdout:
                            lines.append(line.rstrip())
                            if len(lines) > 50:
                                lines.pop(0)
                        code = proc.wait()
                        worker_pids.discard(proc.pid)
                        output = "\n".join(lines[-30:])
                        ok = code == 0 and not any(line.lstrip().startswith("Ошибка:") for line in lines)
                        if ok and not import_created_note(digest):
                            ok, output = False, output + "\nНе найдена созданная заметка в Obsidian."
                    except Exception as exc:
                        output = type(exc).__name__ + ": " + str(exc)
                    with db() as con:
                        con.execute("UPDATE items SET status=?,log=? WHERE job_id=? AND n=?",
                                    ("done" if ok else "failed", output[-12000:], job_id, item["n"]))
                        con.execute("UPDATE jobs SET done=done+?,failed=failed+?,updated=? WHERE id=?",
                                    (int(ok), int(not ok), stamp(), job_id))
        finally:
            with guard:
                worker_running["value"] = False

    @app.get("/")
    def home():
        return send_from_directory(ROOT / "static", "index.html")

    @app.get("/static/<path:name>")
    def static(name):
        return send_from_directory(ROOT / "static", name)

    @app.get("/api/sources")
    def sources():
        return jsonify(source_rows())

    @app.post("/api/sources")
    def add_source():
        data = request.get_json(silent=True) or {}
        raw_path = data.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return jsonify(error="Укажите полный путь к папке на Ubuntu-сервере."), 400
        candidate = Path(raw_path.strip()).expanduser()
        if not candidate.is_absolute():
            return jsonify(error="Нужен абсолютный путь, например /mnt/audio/recordings."), 400
        try:
            candidate = candidate.resolve(strict=True)
        except OSError:
            return jsonify(error="Папка не найдена или недоступна на Ubuntu-сервере."), 400
        if (not candidate.is_dir() or candidate == Path(candidate.anchor)
                or not os.access(candidate, os.R_OK | os.W_OK | os.X_OK)):
            return jsonify(error="Папка должна быть доступна для чтения и записи пользователю Audio Pipeline."), 400
        with sources_guard:
            if source_changes_blocked():
                return jsonify(error="Источники нельзя менять во время обработки или загрузки аудио."), 409
            if candidate in source_dirs:
                return jsonify(error="Эта папка уже добавлена."), 409
            if any(candidate in root.parents or root in candidate.parents for root in source_dirs):
                return jsonify(error="Источники не должны быть вложены друг в друга."), 400
            updated = sorted((*managed_source_dirs, candidate), key=lambda path: str(path).casefold())
            try:
                save_managed_sources(updated)
            except OSError as exc:
                return jsonify(error="Не удалось сохранить список источников: " + str(exc)), 500
            managed_source_dirs.clear()
            managed_source_dirs.update(updated)
            source_dirs[:] = sorted((*configured_source_dirs, *managed_source_dirs), key=lambda path: (path not in configured_source_dirs, str(path).casefold()))
            cfg["source_dirs"] = [str(path) for path in source_dirs]
            cfg["source_dir"] = str(source_dirs[0])
            app.config["SOURCE"] = source_dirs[0]
        return jsonify(sources=source_rows()), 201

    @app.delete("/api/sources/<int:source_id>")
    def remove_source(source_id):
        with sources_guard:
            if source_changes_blocked():
                return jsonify(error="Источники нельзя менять во время обработки или загрузки аудио."), 409
            if source_id < 0 or source_id >= len(source_dirs):
                return jsonify(error="Источник не найден."), 404
            candidate = source_dirs[source_id]
            if candidate not in managed_source_dirs:
                return jsonify(error="Источник из config.yaml нельзя удалить через интерфейс."), 403
            updated = managed_source_dirs - {candidate}
            try:
                save_managed_sources(sorted(updated, key=lambda path: str(path).casefold()))
            except OSError as exc:
                return jsonify(error="Не удалось сохранить список источников: " + str(exc)), 500
            managed_source_dirs.clear()
            managed_source_dirs.update(updated)
            source_dirs[:] = sorted((*configured_source_dirs, *managed_source_dirs), key=lambda path: (path not in configured_source_dirs, str(path).casefold()))
            cfg["source_dirs"] = [str(path) for path in source_dirs]
            cfg["source_dir"] = str(source_dirs[0])
            app.config["SOURCE"] = source_dirs[0]
        return jsonify(sources=source_rows())

    @app.get("/api/overview")
    def overview():
        state = load_state(vault / STATE_FILE)
        files = all_audio_files()
        roots = source_rows()
        counts = {"new": 0, "ok": 0, "error": 0}
        for path in files:
            status = status_for_file(path, state)
            counts[status if status in counts else "new"] += 1
        with db() as con:
            note_count = con.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
            job = con.execute("SELECT id,status,total,done,failed,current,created,updated FROM jobs ORDER BY created DESC LIMIT 1").fetchone()
        external = external_worker()
        queue_summaries = current_external_queues()
        if external or queue_summaries:
            external = external or {}
            external["queues"] = [{"id": q["id"], "status": q["status"],
                                   "completed": q["completed"], "selected": q["selected"],
                                   "current": q["current"]} for q in queue_summaries]
        return jsonify(profile={"model": cfg["model"], "language": cfg["language"],
                                "device": cfg["transcription"]["device"],
                                "compute": cfg["transcription"]["compute_type"],
                                "vad": cfg["transcription"]["vad_filter"]},
                       files=len(files), counts=counts, notes=note_count,
                       external=external, job=dict(job) if job else None,
                       source=(roots[0]["label"] if len(roots) == 1 else str(len(roots)) + " корней"),
                       sources=roots,
                       vault=vault.name)

    @app.get("/api/files")
    def files():
        query = request.args.get("q", "").casefold()
        filt = request.args.get("status", "all")
        sort = request.args.get("sort", "recorded_desc")
        source_filter = request.args.get("source", "all")
        roots, _ = source_snapshot()
        if source_filter != "all":
            try:
                selected_source = int(source_filter)
            except ValueError:
                return jsonify(error="Неизвестный источник аудио."), 400
            if selected_source < 0 or selected_source >= len(roots):
                return jsonify(error="Неизвестный источник аудио."), 400
        else:
            selected_source = None
        state = load_state(vault / STATE_FILE)
        with db() as con:
            note_rows = con.execute("SELECT id,path,source,markdown FROM notes").fetchall()
        note_by_source, note_by_hash, note_details = {}, {}, {}
        for note in note_rows:
            note_details[note["id"]] = (note["markdown"], note["path"])
            if note["source"]:
                note_by_source[str(Path(note["source"]).resolve())] = note["id"]
            digest_match = re.search(r'(?m)^sha256:\s*"?([a-fA-F0-9]{8,64})', note["markdown"])
            if digest_match:
                note_by_hash[digest_match.group(1).lower()[:8]] = note["id"]
        result = []
        extensions = [x.lower() for x in cfg["audio_extensions"]]
        for source_id, root in enumerate(roots):
            if selected_source is not None and source_id != selected_source:
                continue
            for path in find_audio_files(root, extensions):
                status = status_for_file(path, state)
                if filt != "all" and status != filt:
                    continue
                if query and query not in path.name.casefold() and query not in str(path.parent).casefold():
                    continue
                note_id = note_by_source.get(str(path.resolve()))
                if note_id is None:
                    short_hash = hash_from_filename(path)
                    if short_hash:
                        note_id = note_by_hash.get(short_hash)
                if note_id in note_details:
                    recorded_date, date_source = recording_date(*note_details[note_id])
                else:
                    recorded_date, date_source = recording_date("", path)
                result.append({"path": str(path), "name": path.name, "folder": str(path.parent),
                               "status": status, "size": path.stat().st_size, "note_id": note_id,
                               "recorded_date": recorded_date, "date_source": date_source,
                               "source_id": source_id, "source_label": root.name or str(root), "source_root": str(root)})
        if sort == "recorded_asc":
            result.sort(key=lambda x: (x["recorded_date"] is None, x["recorded_date"] or "", x["name"].casefold()))
        elif sort == "name_asc":
            result.sort(key=lambda x: x["name"].casefold())
        elif sort == "name_desc":
            result.sort(key=lambda x: x["name"].casefold(), reverse=True)
        else:
            result.sort(key=lambda x: (x["recorded_date"] is not None, x["recorded_date"] or ""), reverse=True)
        return jsonify(result[:500])

    @app.errorhandler(413)
    def upload_too_large(_error):
        return jsonify(error="Загрузка превышает лимит 8 ГБ на файл."), 413

    @app.post("/api/import-audio")
    def import_audio():
        uploaded = request.files.get("file")
        raw_path = request.form.get("relative_path", "").replace("\\", "/")
        source_value = request.form.get("source_id", "0")
        try:
            source_id = int(source_value)
        except ValueError:
            return jsonify(error="Выберите источник для загрузки."), 400
        roots, _ = source_snapshot()
        if source_id < 0 or source_id >= len(roots):
            return jsonify(error="Выбранный источник не настроен."), 400
        upload_root = roots[source_id]
        if not uploaded or not uploaded.filename or not raw_path:
            return jsonify(error="Выберите аудиофайл или папку."), 400
        parts = raw_path.split("/")
        if (raw_path.startswith("/") or any(part in ("", ".", "..") for part in parts)
                or any(":" in part or re.search(r'[<>:"|?*\x00-\x1f]', part) or part.endswith((" ", "."))
                       for part in parts)):
            return jsonify(error="В пути есть недопустимые компоненты."), 400
        if Path(parts[-1]).suffix.lower() not in {x.lower() for x in cfg["audio_extensions"]}:
            return jsonify(error="Этот формат не поддерживается настройками проекта."), 415

        destination_dir = upload_root.joinpath(*parts[:-1])
        try:
            if not inside(destination_dir, upload_root):
                return jsonify(error="Папка назначения выходит за пределы выбранного источника."), 400
            destination_dir.mkdir(parents=True, exist_ok=True)
            destination_dir = destination_dir.resolve()
            if not inside(destination_dir, upload_root):
                return jsonify(error="Папка назначения выходит за пределы выбранного источника."), 400
        except OSError as exc:
            return jsonify(error="Не удалось открыть папку аудио: " + str(exc)), 500

        temp_path = None
        try:
            with upload_guard:
                expected_size = request.content_length or 0
                if shutil.disk_usage(upload_root).free < expected_size + reserve_free_bytes:
                    return jsonify(error="Недостаточно места: загрузка должна оставить не менее 2 ГБ свободного пространства."), 507
                if shutil.disk_usage(tempfile.gettempdir()).free < expected_size + reserve_free_bytes:
                    return jsonify(error="Недостаточно места во временной папке системы для загрузки."), 507
                digest = hashlib.sha256()
                size = 0
                last_space_check = 0
                with tempfile.NamedTemporaryFile(prefix=".audio-upload-", suffix=".part",
                                                 dir=destination_dir, delete=False) as temp:
                    temp_path = Path(temp.name)
                    while True:
                        chunk = uploaded.stream.read(1024 * 1024)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > max_upload_bytes:
                            return jsonify(error="Загрузка превышает лимит 8 ГБ на файл."), 413
                        if size - last_space_check >= 64 * 1024 * 1024:
                            if shutil.disk_usage(upload_root).free < reserve_free_bytes:
                                return jsonify(error="Загрузка остановлена, чтобы оставить 2 ГБ свободного места."), 507
                            last_space_check = size
                        digest.update(chunk)
                        temp.write(chunk)
                if size == 0:
                    return jsonify(error="Файл пустой."), 400

                original = destination_dir / parts[-1]
                existing = next((entry for entry in destination_dir.iterdir()
                                 if entry.name.casefold() == original.name.casefold()), None)
                if existing and existing.is_file() and not existing.is_symlink():
                    if file_hash(existing) == digest.hexdigest():
                        return jsonify(imported=False, duplicate=True,
                                       path=str(existing.relative_to(upload_root)), size=size), 200
                target = original
                if existing:
                    number = 2
                    while any(entry.name.casefold() == target.name.casefold()
                              for entry in destination_dir.iterdir()):
                        target = original.with_name(original.stem + " (" + str(number) + ")" + original.suffix)
                        number += 1
                os.replace(temp_path, target)
                temp_path = None
                return jsonify(imported=True, duplicate=False,
                               path=str(target.relative_to(upload_root)), size=size), 201
        except OSError as exc:
            return jsonify(error="Не удалось сохранить аудио: " + str(exc)), 500
        finally:
            if temp_path and temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

    @app.post("/api/jobs")
    def enqueue():
        data = request.get_json(silent=True) or {}
        paths = data.get("paths")
        if not isinstance(paths, list) or not paths or len(paths) > 100:
            return jsonify(error="Выберите от 1 до 100 аудиофайлов."), 400
        if external_worker():
            return jsonify(error="Уже работает пакетный обработчик. Дождитесь его завершения."), 409
        state = load_state(vault / STATE_FILE)
        valid = []
        for value in paths:
            path = Path(str(value)).resolve()
            if (source_for_path(path)[0] is None or not path.is_file()
                    or path.suffix.lower() not in [x.lower() for x in cfg["audio_extensions"]]):
                return jsonify(error="Выбран файл вне настроенных источников аудио или неизвестного формата."), 400
            if status_for_file(path, state) == "ok":
                return jsonify(error="Файл уже обработан: " + path.name), 409
            if str(path) not in valid:
                valid.append(str(path))
        job_id, ts = uuid.uuid4().hex[:12], stamp()
        with db() as con:
            con.execute("INSERT INTO jobs(id,status,total,created,updated) VALUES(?,?,?,?,?)",
                        (job_id, "queued", len(valid), ts, ts))
            con.executemany("INSERT INTO items(job_id,n,source) VALUES(?,?,?)",
                            [(job_id, n, p) for n, p in enumerate(valid)])
        start_worker()
        return jsonify(id=job_id, total=len(valid), status="queued"), 202

    @app.get("/api/jobs")
    def jobs():
        with db() as con:
            result = [dict(row) for row in con.execute("SELECT * FROM jobs ORDER BY created DESC LIMIT 30")]
            for job in result:
                job["items"] = [dict(row) for row in con.execute(
                    "SELECT n,source,status,log FROM items WHERE job_id=? ORDER BY n", (job["id"],))]
        return jsonify(jobs=result, external=external_worker(),
                       external_queues=current_external_queues())

    @app.post("/api/reprocess-runs/<run_id>/start")
    def start_prepared_reprocess(run_id):
        if not re.fullmatch(r"reprocess-[A-Za-z0-9_-]+", run_id):
            return jsonify(error="Некорректный идентификатор партии."), 400
        run_dir = (ROOT / "data" / run_id).resolve()
        if run_dir.parent != (ROOT / "data").resolve():
            return jsonify(error="Папка партии находится вне data."), 400
        worker_script = ROOT / "scripts" / "reprocess_batch_worker.py"
        state_path = run_dir / "state.json"
        manifest_path = run_dir / "manifest.json"
        with reprocess_start_guard:
            if external_worker():
                return jsonify(error="Другой пакетный обработчик уже работает."), 409
            with db() as con:
                own_active = con.execute(
                    "SELECT 1 FROM jobs WHERE status IN ('queued','running') LIMIT 1"
                ).fetchone()
            if own_active:
                return jsonify(error="Сначала дождитесь завершения очереди Audio Studio."), 409
            if not worker_script.is_file() or not state_path.is_file() or not manifest_path.is_file():
                return jsonify(error="Не найдена подготовленная партия или сценарий запуска."), 404
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                return jsonify(error="Не удалось прочитать состояние или manifest партии."), 409
            if state.get("status") != "prepared":
                return jsonify(error="Запуск доступен только для партии со статусом prepared."), 409
            entries = manifest.get("notes")
            if (not isinstance(entries, list) or not entries
                    or len(entries) != state.get("selected")
                    or len(entries) != manifest.get("count")):
                return jsonify(error="Manifest и состояние партии не совпадают."), 409
            backup_dir = run_dir / "note-backups-before-reprocess"
            if not backup_dir.is_dir() or any(not (backup_dir / Path(item.get("note", "")).name).is_file()
                                              for item in entries):
                return jsonify(error="В партии отсутствуют резервные копии некоторых заметок."), 409
            run_log = run_dir / "run.log"
            try:
                with run_log.open("ab") as log:
                    proc = subprocess.Popen(
                        [sys.executable, "-u", str(worker_script), "--run-dir", str(run_dir)],
                        cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                        stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
                pid_tmp = run_dir / "pid.tmp"
                pid_tmp.write_text(str(proc.pid) + "\n", encoding="ascii")
                os.replace(pid_tmp, run_dir / "pid")
            except OSError as exc:
                return jsonify(error="Не удалось запустить обработчик: " + str(exc)), 500
        return jsonify(id=run_id, pid=proc.pid, selected=len(entries), status="starting"), 202

    @app.get("/api/notes")
    def notes():
        query, filt = request.args.get("q", ""), request.args.get("filter", "all")
        sort = request.args.get("sort", "recorded_desc")
        with db() as con:
            if query and fts_query(query):
                try:
                    rows = con.execute("SELECT n.id,n.path,n.source,n.title,n.disk_hash,n.updated,n.recorded_date FROM notes n JOIN notes_search f ON f.rowid=n.id WHERE notes_search MATCH ?",
                                        (fts_query(query),)).fetchall()
                except sqlite3.OperationalError:
                    rows = con.execute("SELECT id,path,source,title,disk_hash,updated,recorded_date FROM notes WHERE markdown LIKE ? OR title LIKE ? OR source LIKE ?",
                                       ("%"+query+"%", "%"+query+"%", "%"+query+"%")).fetchall()
            else:
                rows = con.execute("SELECT id,path,source,title,disk_hash,updated,recorded_date FROM notes").fetchall()
        result = []
        for row in rows:
            item = dict(row)
            path = Path(item["path"])
            disk_hash = sha(path.read_text(encoding="utf-8")) if path.is_file() else ""
            item["external_change"] = bool(disk_hash and disk_hash != item["disk_hash"])
            if filt == "changed" and not item["external_change"]:
                continue
            if filt == "has_audio" and not item["source"]:
                continue
            result.append(item)
        if sort == "recorded_asc":
            result.sort(key=lambda x: (x["recorded_date"] is None, x["recorded_date"] or "", x["title"].casefold()))
        elif sort == "title_asc":
            result.sort(key=lambda x: x["title"].casefold())
        elif sort == "title_desc":
            result.sort(key=lambda x: x["title"].casefold(), reverse=True)
        elif sort == "updated_desc":
            result.sort(key=lambda x: x["updated"], reverse=True)
        else:
            result.sort(key=lambda x: (x["recorded_date"] is not None, x["recorded_date"] or ""), reverse=True)
        return jsonify(result[:1000])

    @app.post("/api/library/import")
    def import_library():
        notes_dir.mkdir(parents=True, exist_ok=True)
        return jsonify(imported=sum(index_note(p) for p in notes_dir.glob("*.md")))

    @app.post("/api/notes/<int:note_id>/refresh")
    def refresh_note(note_id):
        with db() as con:
            row = con.execute("SELECT path FROM notes WHERE id=?", (note_id,)).fetchone()
        if not row:
            abort(404)
        if not index_note(row["path"]):
            return jsonify(error="Не удалось перечитать заметку из Obsidian."), 409
        return get_note(note_id)

    @app.get("/api/notes/<int:note_id>")
    def get_note(note_id):
        with db() as con:
            row = con.execute("SELECT * FROM notes WHERE id=?", (note_id,)).fetchone()
        if not row:
            abort(404)
        return jsonify(dict(row))

    @app.put("/api/notes/<int:note_id>")
    def save_note(note_id):
        data = request.get_json(silent=True) or {}
        text, expected = data.get("markdown"), data.get("expected_hash")
        if not isinstance(text, str) or not isinstance(expected, str):
            return jsonify(error="Не передан текст или контрольная версия."), 400
        if len(text.encode("utf-8")) > 2 * 1024 * 1024:
            return jsonify(error="Заметка больше 2 МБ."), 413
        with db() as con:
            row = con.execute("SELECT * FROM notes WHERE id=?", (note_id,)).fetchone()
            if not row:
                abort(404)
            path = Path(row["path"]).resolve()
            if not inside(path, notes_dir):
                return jsonify(error="Путь заметки вне transcripts."), 400
            disk_hash = sha(path.read_text(encoding="utf-8")) if path.is_file() else ""
            if disk_hash != expected:
                return jsonify(error="Заметка изменена вне интерфейса. Перезагрузите её перед сохранением."), 409
            temp = path.with_name(path.name + ".ui.tmp")
            temp.write_text(text, encoding="utf-8")
            os.replace(temp, path)
            digest, title = sha(text), title_of(text, path.stem)
            recorded_date, _ = recording_date(text, path)
            con.execute("UPDATE notes SET title=?,markdown=?,disk_hash=?,updated=?,recorded_date=? WHERE id=?",
                        (title, text, digest, stamp(), recorded_date, note_id))
            con.execute("DELETE FROM notes_search WHERE rowid=?", (note_id,))
            con.execute("INSERT INTO notes_search(rowid,title,source,markdown) VALUES(?,?,?,?)",
                        (note_id, title, row["source"], text))
        return jsonify(saved=True, hash=digest)

    @app.get("/api/audio/<int:note_id>")
    def audio(note_id):
        with db() as con:
            row = con.execute("SELECT source FROM notes WHERE id=?", (note_id,)).fetchone()
        if not row or not row["source"]:
            abort(404)
        path = Path(row["source"]).resolve()
        if source_for_path(path)[0] is None or not path.is_file():
            abort(404)
        return send_file(path, conditional=True)

    @app.post("/api/backup")
    def backup():
        target = dbfile.parent / "backups" / ("audio-pipeline-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".sqlite3")
        with db() as source, sqlite3.connect(target) as dest:
            source.backup(dest)
        return jsonify(file=target.name)

    return app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Локальный интерфейс Audio Pipeline")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        app = create_app(args.config)
    except (ConfigError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print("Audio Pipeline: http://127.0.0.1:" + str(args.port) + " (локальный доступ)")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)

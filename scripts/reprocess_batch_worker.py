import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = None
VAULT = None
PREVIEW_DIR = None
MANIFEST = None
STATE = None
BACKUPS = None
WORK = None
STAMP = None
sys.path.insert(0, str(ROOT))
import yaml
from faster_whisper import WhisperModel
from pipeline import transcribe


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(state):
    temporary = STATE.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(STATE)


def replace_section(text, heading, content):
    pattern = r'(?ms)^' + re.escape(heading) + r'\s*\n.*?(?=^## |\Z)'
    updated, count = re.subn(pattern, lambda _: heading + '\n\n' + content.rstrip() + '\n\n', text, count=1)
    if count != 1:
        raise ValueError('Expected section ' + heading)
    return updated


def set_model_text(text, transcript):
    model_heading = '### Расшифровка с помощью модели'
    manual_heading = '### Расшифровка ручная'
    if re.search(r'(?m)^' + re.escape(model_heading) + r'\s*$', text):
        pattern = r'(?ms)^' + re.escape(model_heading) + r'\s*\n.*?(?=^### |^## |\Z)'
        return re.sub(pattern, lambda _: model_heading + '\n\n' + transcript.strip() + '\n\n', text, count=1)
    section = re.search(r'(?m)^## Расшифровка\s*$', text)
    if not section:
        raise ValueError('No Расшифровка section')
    after = text[section.end():]
    next_section = re.search(r'(?m)^## ', after)
    end = section.end() + next_section.start() if next_section else len(text)
    body = text[section.end():end]
    if re.search(r'(?m)^' + re.escape(manual_heading) + r'\s*$', body):
        return text[:end].rstrip() + '\n\n' + model_heading + '\n\n' + transcript.strip() + '\n\n' + text[end:]
    return text[:section.end()] + '\n\n' + model_heading + '\n\n' + transcript.strip() + '\n\n' + text[end:]


def add_preview(text, audio_name):
    heading = '## Аудио для ручной проверки'
    content = (f'![[Expeditions/audio_preview/{audio_name}]]\n\n'
               'Облегчённая MP3-копия: 64 кбит/с, моно; мягкое шумоподавление. '
               'Ссылки на исходный файл сохранены.')
    if re.search(r'(?m)^' + re.escape(heading) + r'\s*$', text):
        return replace_section(text, heading, content)
    section = re.search(r'(?m)^## Расшифровка\s*$', text)
    if not section:
        raise ValueError('No Расшифровка section for preview insertion')
    return text[:section.start()] + heading + '\n\n' + content + '\n\n' + text[section.start():]


def mark_empty_result(text):
    notice = '> Повторное распознавание без VAD не вернуло текст; прежняя расшифровка сохранена. Проверьте MP3 вручную.'
    heading = '### Расшифровка с помощью модели'
    match = re.search(r'(?m)^' + re.escape(heading) + r'\s*$', text)
    if match:
        after = text[match.end():]
        if notice not in after:
            return text[:match.end()] + '\n\n' + notice + '\n' + after
        return text
    section = re.search(r'(?m)^## Расшифровка\s*$', text)
    if section:
        after = text[section.end():]
        manual = re.search(r'(?m)^### Расшифровка ручная\s*$', after)
        if manual:
            at = section.end() + manual.start()
            return text[:at] + heading + '\n\n' + notice + '\n\n' + text[at:]
        return text[:section.end()] + '\n\n' + heading + '\n\n' + notice + '\n' + after
    return text.rstrip() + '\n\n## Расшифровка\n\n' + heading + '\n\n' + notice + '\n'


def mark_summary(text):
    match = re.search(r'(?m)^## Summary\s*$', text)
    if not match:
        return text
    after = text[match.end():]
    notice = '> Сохранено прежнее резюме; после обновления расшифровки его нужно проверить.'
    if notice not in after:
        text = text[:match.end()] + '\n\n' + notice + '\n\n' + after.lstrip('\n')
    return text


def frontmatter(text):
    parts = text.split('---', 2)
    if len(parts) != 3:
        raise ValueError('Malformed YAML frontmatter')
    front = parts[1]
    front, quality_count = re.subn(r'(?m)^recognition_quality:.*$', 'recognition_quality: "unknown"', front, count=1)
    front, summary_count = re.subn(r'(?m)^summary_status:.*$', 'summary_status: pending', front, count=1)
    if quality_count != 1 or summary_count != 1:
        raise ValueError('Missing recognition metadata')
    return '---' + front + '---' + parts[2]


def make_preview(source, mp3):
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    part = mp3.with_name(mp3.stem + '.part.mp3')
    subprocess.run([
        'ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-i', str(source),
        '-vn', '-af', 'afftdn=nr=6:nf=-40:tn=1', '-ar', '16000', '-ac', '1',
        '-c:a', 'libmp3lame', '-b:a', '64k', str(part),
    ], check=True)
    if not part.is_file() or part.stat().st_size == 0:
        raise RuntimeError('MP3 preview is empty')
    part.replace(mp3)


def main():
    global RUN, VAULT, PREVIEW_DIR, MANIFEST, STATE, BACKUPS, WORK, STAMP
    parser = argparse.ArgumentParser(description='Run one prepared audio reprocessing batch')
    parser.add_argument('--run-dir', required=True, help='Prepared data/reprocess-* directory')
    args = parser.parse_args()
    RUN = Path(args.run_dir).expanduser().resolve()
    if RUN.parent != (ROOT / 'data').resolve() or not RUN.name.startswith('reprocess-'):
        raise RuntimeError('Run directory must be a direct data/reprocess-* child')
    MANIFEST = RUN / 'manifest.json'
    STATE = RUN / 'state.json'
    BACKUPS = RUN / 'note-backups-before-reprocess'
    WORK = RUN / 'work'
    STAMP = RUN.name.removeprefix('reprocess-') + '_no_vad'
    if not MANIFEST.is_file() or not STATE.is_file() or not BACKUPS.is_dir():
        raise RuntimeError('Prepared batch files are incomplete')
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    state = json.loads(STATE.read_text(encoding='utf-8'))
    if state.get('status') != 'prepared':
        raise RuntimeError('Unexpected state; refusing to start')
    if len(manifest.get('notes', [])) != int(state.get('selected', -1)):
        raise RuntimeError('Manifest and state selection counts differ')
    WORK.mkdir(exist_ok=True)
    config = yaml.safe_load((ROOT / 'config.yaml').read_text(encoding='utf-8'))
    tr = config['transcription']
    if config['model'] != 'large-v3' or tr['condition_on_previous_text'] is not False or tr.get('hotwords') not in ([], None):
        raise RuntimeError('Live configuration changed after preparation')
    VAULT = Path(config['obsidian_dir']).expanduser()
    if not VAULT.is_absolute():
        VAULT = ROOT / VAULT
    PREVIEW_DIR = VAULT.resolve() / 'audio_preview'
    state.update(status='running', preset=manifest['preset'])
    save(state)
    model = WhisperModel('large-v3', device='cpu', compute_type='float32', cpu_threads=6, local_files_only=True)
    for entry in manifest['notes']:
        note = Path(entry['note'])
        key = str(note)
        if key in state['completed']:
            continue
        state.update(current=key, current_status='starting', last_updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        save(state)
        wav = WORK / (note.stem + '.wav')
        try:
            if not note.is_file() or sha(note) != entry['note_sha256']:
                raise RuntimeError('Note changed after preparation; refusing overwrite')
            source = Path(entry['source'])
            if not source.is_file() or sha(source) != entry['sha256']:
                raise RuntimeError('Source missing or SHA-256 mismatch')
            raw = note.read_text(encoding='utf-8')
            backup = BACKUPS / note.name
            if not backup.is_file() or sha(backup) != entry['note_sha256']:
                raise RuntimeError('Current-version backup missing or hash mismatch')
            subprocess.run([
                'ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-i', str(source),
                '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(wav),
            ], check=True)
            rows, transcript = transcribe(
                model, wav, 'ru', vad_filter=False, condition_on_previous_text=False,
                initial_prompt=None, prompt_reset_on_temperature=0.5, hotwords=None,
            )
            audio_name = note.stem + '_mild_' + STAMP + '.mp3'
            mp3 = PREVIEW_DIR / audio_name
            make_preview(source, mp3)
            if transcript.strip():
                updated = set_model_text(raw, transcript)
                timeline = '\n'.join('- [%.1f–%.1f] %s' % (start, end, text) for start, end, text in rows)
                if re.search(r'(?m)^## С таймкодами\s*$', updated):
                    updated = replace_section(updated, '## С таймкодами', timeline or '_Таймкоды не получены._')
                else:
                    updated = updated.rstrip() + '\n\n## С таймкодами\n\n' + (timeline or '_Таймкоды не получены._') + '\n'
                result_kind = 'transcribed'
            else:
                updated = mark_empty_result(raw)
                result_kind = 'empty_transcript_saved_for_manual_review'
            updated = add_preview(updated, audio_name)
            if transcript.strip():
                updated = mark_summary(updated)
                updated = frontmatter(updated)
            if sha(source) != entry['sha256'] or sha(note) != entry['note_sha256']:
                raise RuntimeError('Source or note changed while processing')
            candidate = WORK / (note.stem + '.candidate.md')
            candidate.write_text(updated, encoding='utf-8')
            temporary = note.with_name(note.name + '.retry.tmp')
            with temporary.open('x', encoding='utf-8') as stream:
                stream.write(updated)
            temporary.replace(note)
            if sha(note) != hashlib.sha256(updated.encode('utf-8')).hexdigest():
                raise RuntimeError('Post-write hash mismatch')
            state['completed'].append(key)
            if result_kind == 'transcribed':
                state['transcribed'].append(key)
            else:
                state['empty_transcript'].append(key)
            state['failed'].pop(key, None)
            state.update(current_status=result_kind, last_result={
                'note': key, 'result': result_kind, 'seconds': entry['duration_seconds'],
                'transcript_chars': len(transcript.strip()), 'segments': len(rows),
                'last_segment_end': rows[-1][1] if rows else None,
                'mp3': str(mp3), 'backup': str(backup), 'preset': manifest['preset'],
            })
            (WORK / (note.stem + '.json')).write_text(json.dumps(state['last_result'], ensure_ascii=False, indent=2), encoding='utf-8')
            save(state)
            print(json.dumps(state['last_result'], ensure_ascii=False), flush=True)
        except Exception as error:
            state.setdefault('failed', {})[key] = type(error).__name__ + ': ' + str(error)
            state.update(current_status='failed', last_updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
            save(state)
            print(json.dumps({'note': key, 'error': state['failed'][key]}, ensure_ascii=False), flush=True)
        finally:
            if wav.exists():
                wav.unlink()
    if state.get('failed'):
        status = 'completed_with_errors'
    elif state.get('empty_transcript'):
        status = 'completed_with_manual_review'
    else:
        status = 'completed'
    state.update(status=status, current=None, current_status='completed', last_updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    save(state)
    print(json.dumps({'status': status, 'completed': len(state['completed']), 'transcribed': len(state['transcribed']), 'empty_transcript': len(state['empty_transcript']), 'failed': state.get('failed', {})}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

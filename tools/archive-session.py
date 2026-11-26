#!/usr/bin/env python3
"""Preserve completed sessions with zstd-3 payloads and readable summaries/manifests.

Manifest hashes and part sizes describe decompressed content. Use --verify TURN to check a
published archive independently of the local logs. Read payloads with tools/evidence_io.py read PATH.
"""
import argparse
from collections import Counter
import errno
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any
import evidence_io

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / 'research'
LOGS = RESEARCH / 'logs'
DEST = RESEARCH / 'provenance/session-records'
OUTPUT_PART_BYTES = 32 * 1024 * 1024


def digest(path: Path) -> str:
    return evidence_io.digest(path)


def saved_file(root: Path, name: str, kind: str) -> Path:
    relative = Path(name)
    path = (root / relative).resolve()
    if relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(root.resolve()):
        raise RuntimeError(f'Unsafe {kind} path: {name}')
    if not path.is_file():
        raise RuntimeError(f'Missing {kind}: {path}')
    return path


def output_chunks(stream):
    """Keep every byte, avoiding cuts inside valid UTF-8 characters."""
    pending = b''
    while data := stream.read(OUTPUT_PART_BYTES - len(pending)):
        data = pending + data
        end = len(data)
        start = end - 1
        while start >= max(0, end - 4) and data[start] & 0xc0 == 0x80:
            start -= 1
        if start >= 0:
            lead = data[start]
            width = 4 if 0xf0 <= lead <= 0xf4 else 3 if 0xe0 <= lead <= 0xef \
                else 2 if 0xc2 <= lead <= 0xdf else 1
            if end - start < width:
                end = start
        if end:
            yield data[:end]
        pending = data[end:]
    if pending:
        yield pending


def verify_parts(target: Path, entry: dict[str, Any]) -> None:
    whole = hashlib.sha256()
    if not isinstance(entry['archived_parts'], list) or not entry['archived_parts']:
        raise RuntimeError('Empty archived output part list')
    for part in entry['archived_parts']:
        if type(part['bytes']) is not int or part['bytes'] <= 0:
            raise RuntimeError(f'Invalid archived output part size: {part["archived_path"]}')
        saved = saved_file(target, part['archived_path'], 'archived output part')
        single = hashlib.sha256()
        size = 0
        with evidence_io.open_binary(saved) as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                whole.update(block)
                single.update(block)
                size += len(block)
        if size != part['bytes'] or single.hexdigest() != part['sha256']:
            raise RuntimeError(f'Archived output part changed: {saved}')
    if whole.hexdigest() != entry['sha256']:
        raise RuntimeError('Archived output parts do not reconstruct the original hash')


def archive_parts(source: Path, target: Path, name: str, original: str, source_hash: str) -> dict[str, Any]:
    parts = []
    whole = hashlib.sha256()
    with source.open('rb') as stream:
        for block in output_chunks(stream):
            part_name = name + f'.part-{len(parts) + 1:04d}.zst'
            destination = target / part_name
            destination.parent.mkdir(parents=True, exist_ok=True)
            part_hash = hashlib.sha256(block).hexdigest()
            if destination.exists() and digest(destination) != part_hash:
                raise RuntimeError(f'Refusing to overwrite different output part: {destination}')
            if not destination.exists():
                with evidence_io.compressed_writer(destination) as output:
                    output.write(block)
            whole.update(block)
            parts.append({'archived_path': part_name, 'bytes': len(block),
                          'sha256': part_hash})
    if whole.hexdigest() != source_hash:
        raise RuntimeError(f'Source changed during archival: {source}')
    entry = {'original_path': original,
             'archived_parts': parts, 'sha256': source_hash}
    verify_parts(target, entry)
    return entry


def canonical_report(event: dict[str, Any]) -> Path | None:
    """A declared --out report may replace an identical captured output."""
    command = event.get('command', [])
    if '--out' not in command:
        return None
    position = command.index('--out') + 1
    if position >= len(command):
        return None
    candidate = Path(command[position])
    if not candidate.is_absolute():
        # Protected commands run from the checkout root. Never use a historical
        # machine's absolute cwd to locate evidence after moving a checkout.
        candidate = RESEARCH.parent / candidate
    candidate = candidate.resolve()
    if not candidate.exists() and candidate.suffix != '.zst':
        candidate = candidate.with_name(candidate.name + '.zst').resolve()
    if candidate.is_relative_to((RESEARCH / 'results').resolve()) and candidate.is_file():
        return candidate
    return None


def completed(events: list[dict]) -> bool:
    starts = Counter(e.get('id') for e in events if e['event'] == 'run_start')
    ends = Counter(e.get('id') for e in events if e['event'] == 'run_end')
    return any(e['event'] == 'stop' for e in events) and not (starts - ends)


def journal_output(name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute():
        # Historical journals may predate a checkout move. Their original_path
        # records use the portable research/logs suffix.
        for index in reversed(range(len(relative.parts) - 1)):
            if relative.parts[index:index + 2] == ('research', 'logs'):
                relative = Path(*relative.parts[index + 1:])
                break
    if not relative.is_relative_to('logs') or '..' in relative.parts:
        raise RuntimeError(f'Unexpected output path in journal: {name}')
    return relative


def archive_exclusions() -> dict[str, str]:
    path = RESEARCH / 'provenance/archive-exclusions.json'
    return json.loads(path.read_bytes()) if path.exists() else {}


def verify_archive(target: Path, name: str) -> list[dict]:
    if target.is_symlink():
        raise RuntimeError(f'Unsafe archive directory: {target}')
    index = saved_file(target, 'manifest.json', 'archive manifest')
    manifest = json.loads(index.read_bytes())
    if not isinstance(manifest, list) or not manifest:
        raise RuntimeError(f'Empty or invalid archive manifest: {index}')
    journal = None
    originals = set()
    exclusions = archive_exclusions()
    for row in manifest:
        original = row['original_path']
        if original in originals or not re.fullmatch('[0-9a-f]{64}', row['sha256']):
            raise RuntimeError(f'Duplicate original or invalid SHA-256: {original}')
        originals.add(original)
        if original in exclusions and not row.get('omitted'):
            raise RuntimeError(f'Archive includes an excluded output: {original}')
        kinds = row.keys() & {'omitted', 'archived_path', 'archived_parts', 'canonical_path'}
        if len(kinds) != 1:
            raise RuntimeError(f'Expected one evidence location: {original}')
        if original in (f'logs/{name}.jsonl', f'logs/{name}.summary.json') and 'archived_path' not in row:
            raise RuntimeError(f'Missing archived journal or summary: {original}')
        if 'omitted' in row:
            if row['omitted'] is not True or not isinstance(row.get('reason'), str) or not row['reason'].strip():
                raise RuntimeError(f'Invalid omission record: {original}')
            continue
        if 'archived_parts' in row:
            verify_parts(target, row)
            continue
        if 'canonical_path' in row:
            relative = Path(row['canonical_path'])
            results = RESEARCH / 'results'
            if not relative.is_relative_to('results') or not results.resolve().is_relative_to(RESEARCH.resolve()):
                raise RuntimeError(f'Unsafe canonical evidence path: {relative}')
            saved = saved_file(results, str(relative.relative_to('results')), 'canonical evidence')
        else:
            saved = saved_file(target, row['archived_path'], 'archived evidence')
        if digest(saved) != row['sha256']:
            raise RuntimeError(f'Archived evidence changed: {saved}')
        if original == f'logs/{name}.jsonl':
            journal = saved
    if journal is None:
        raise RuntimeError(f'Missing journal in {index}')
    with evidence_io.open_binary(journal) as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    expected = {f'logs/{name}.jsonl', f'logs/{name}.summary.json'}
    expected.update(str(journal_output(e['output'])) for e in events if e['event'] == 'run_start' and e.get('output'))
    if expected != originals:
        raise RuntimeError(f'Archive inventory differs from journal: {sorted(expected ^ originals)}')
    if not completed(events):
        raise RuntimeError(f'Archived session is unfinished: {name}')
    return manifest


def build_archive(target: Path, sources: list) -> list[dict]:
    exclusions = archive_exclusions()
    manifest = []
    for source, name, original_path, canonical in sources:
        source_hash = digest(source)
        if original_path in exclusions:
            manifest.append({'original_path': original_path, 'omitted': True,
                             'sha256': source_hash, 'reason': exclusions[original_path]})
            continue
        if canonical and digest(canonical) == source_hash:
            manifest.append({'original_path': original_path,
                             'canonical_path': str(canonical.relative_to(RESEARCH)),
                             'sha256': source_hash})
            continue
        if name.startswith('outputs/') and source.stat().st_size > OUTPUT_PART_BYTES:
            manifest.append(archive_parts(source, target, name, original_path, source_hash))
            continue
        saved_name = name if name == 'summary.json' else name + '.zst'
        destination = target / saved_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.suffix == '.zst':
            evidence_io.compress_file(source, destination)
        else:
            shutil.copyfile(source, destination)
        manifest.append({'original_path': original_path,
                         'archived_path': saved_name, 'sha256': source_hash})
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def archive(path: Path) -> bool:
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not completed(events):
        return False
    target = DEST / path.stem
    summary = path.with_suffix('.summary.json')
    if not summary.is_file():
        raise RuntimeError(f'Missing summary: run ./compute.sh report {path.stem}')
    sources = [(path, 'session.jsonl', str(path.relative_to(RESEARCH)), None),
               (summary, 'summary.json', str(summary.relative_to(RESEARCH)), None)]
    for event in events:
        if event['event'] == 'run_start' and event.get('output'):
            original = journal_output(event['output'])
            output = saved_file(LOGS, str(original.relative_to('logs')), 'session output')
            sources.append((output, 'outputs/' + original.name, str(original), canonical_report(event)))
    if target.exists() or target.is_symlink():
        if target.is_dir() and not target.is_symlink() and not (target / 'manifest.json').exists():
            raise RuntimeError(f'Archive directory has no manifest: {target}. Inspect it and move it aside to retry.')
        prior = verify_archive(target, path.stem)
        current = [(original, digest(source)) for source, _, original, _ in sources]
        if [(row['original_path'], row['sha256']) for row in prior] != current:
            raise RuntimeError(f'Archived evidence changed: {target}')
        return True
    DEST.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.archive-', dir=DEST) as temp:
        staged = Path(temp) / path.stem
        staged.mkdir()
        manifest = build_archive(staged, sources)
        verify_archive(staged, path.stem)
        try:
            staged.rename(target)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            if verify_archive(target, path.stem) != manifest:
                raise RuntimeError(f'Concurrent archive differs: {target}') from error
    return True


def local_sessions():
    for path in sorted(LOGS.glob('*.jsonl')):
        if path.name.startswith('cli_test_'):
            continue
        if not path.with_suffix('.summary.json').exists():
            # The logs directory also contains general JSONL ledgers without session events.
            with path.open() as stream:
                first = next((json.loads(line) for line in stream if line.strip()), {})
            if not isinstance(first, dict) or 'event' not in first:
                continue
        yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sessions', nargs='*', metavar='TURN')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--all-completed', action='store_true', help='archive all completed local sessions')
    mode.add_argument('--verify', action='store_true', help='verify the named published archives without writing')
    mode.add_argument('--self-test', action='store_true', help='run the portable archival and finalization fixtures')
    args = parser.parse_args()
    if (args.all_completed or args.self_test) and args.sessions:
        parser.error('This mode takes no session names')
    if args.self_test:
        return subprocess.run([sys.executable, '-m', 'unittest', 'test_archive_reports',
                               'test_finish_turn.FinalizationTest.test_complete_and_start_next',
                               'test_finish_turn.FinalizationTest.test_retry_after_archive_failure'],
                              cwd=ROOT / 'tools/tests').returncode
    for name in args.sessions:
        if not name or Path(name).name != name or name in ('.', '..'):
            parser.error('Use session names, not paths')
    if not args.all_completed and not args.sessions:
        parser.error('Provide session names or --all-completed')
    if args.verify:
        for name in args.sessions:
            rows = verify_archive(DEST / name, name)
            omitted = [row for row in rows if row.get('omitted')]
            for row in omitted:
                print(f'Omitted {row["original_path"]} (content unavailable): {row["reason"]}')
            print(f'{name}: verified {len(rows) - len(omitted)} evidence records; {len(omitted)} omitted.')
        return 0
    if args.all_completed:
        paths = local_sessions()
    else:
        paths = [LOGS / (name + '.jsonl') for name in args.sessions]
    count = 0
    for path in paths:
        if archive(path):
            count += 1
        elif not args.all_completed:
            raise RuntimeError(f'Unfinished session: {path.stem}')
    print(f'Preserved {count} completed sessions in research/provenance/session-records/.')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f'archive-session: {error}')

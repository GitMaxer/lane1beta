"""Reproduce the Blue regression and published-evidence integrity checks.

Run as a module from the repository root in the pinned CPU environment.
Evidence verification is read-only and does not execute native simulation.
Stage manifests are historical; their latest declaration for each filename
is checked, not every obsolete revision against the current branch.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import lzma
import tempfile
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
PKG = __package__


def _safe(name):
    if not isinstance(name, str) or not name or Path(name).name != name or name in ('.', '..'):
        raise ValueError(f'not a local filename: {name!r}')
    return name


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read(directory, name):
    return (directory / _safe(name)).read_bytes()


def _verify(data, sha, size, name):
    if len(data) != size or _sha(data) != sha:
        raise ValueError(f'invalid evidence length/hash: {name}')


def _declared_file(row):
    name = row.get('file', row.get('path'))
    sha = row.get('sha256', row.get('compressed_sha256'))
    size = row.get('bytes', row.get('nbytes', row.get('compressed_bytes')))
    if name is None or sha is None or size is None:
        raise ValueError(f'incomplete evidence declaration: {row}')
    return _safe(name), sha, size


def verify_evidence(directory):
    directory = Path(directory)
    latest = {}
    stages = ([directory/'INITIAL_MANIFEST.json'] +
              sorted(directory.glob('STAGE*_MANIFEST.json'),
                     key=lambda p: int(p.name.removeprefix('STAGE').split('_')[0])))
    stages = [p for p in stages if p.is_file()]
    if not stages:
        raise ValueError('published stage manifests missing; use the complete branch evidence directory')
    for p in stages:
        manifest = json.loads(p.read_bytes())
        latest.update(manifest['files'])
    for name, row in latest.items():
        data = _read(directory, name)
        _verify(data, row['sha256'], row['size'], name)
        if 'git_blob' in row:
            git_blob = hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            if git_blob != row['git_blob']:
                raise ValueError(f'invalid Git blob: {name}')

    # Older compressed files exceeding the file cap were published in
    # lossless byte fragments. Verify logical streams without writing a file.
    sharded = {}
    shard_rows = {}
    for p in sorted(directory.glob('*receipt_parts.json')):
        for name, row in json.loads(p.read_bytes()).items():
            data_parts = []
            for part in row['parts']:
                data = _read(directory, part['name'])
                _verify(data, part['sha256'], part['size'], part['name'])
                data_parts.append(data)
            data = b''.join(data_parts)
            _verify(data, row['sha256'], row['size'], name)
            name = _safe(name)
            sharded[name] = (row['sha256'], row['size'])
            shard_rows[name] = tuple(part['name'] for part in row['parts'])

    declarations = 0
    for p in sorted(directory.glob('*_index.json')) + sorted(directory.glob('*_manifest.json')):
        obj = json.loads(p.read_bytes())
        # Collision-hash per-domain summaries are logical JSON shards rather
        # than byte fragments. Their manifest commits to canonical JSON;
        # original whitespace bytes need not be distributed.
        if isinstance(obj, list):
            for row in obj:
                if set(row) != {'file', 'bytes', 'sha256', 'parts', 'canonical_logical_sha'}:
                    raise ValueError(f'unknown logical summary manifest: {p.name}')
                name = _safe(row['file'])
                domains = [json.loads(_read(directory, part)) for part in row['parts']]
                reconstructed = {'domains': domains, 'new_physical_ticks': 0}
                canonical = json.dumps(reconstructed, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
                if _sha(canonical) != row['canonical_logical_sha']:
                    raise ValueError(f'logical reconstruction mismatch: {name}')
                if (directory/name).is_file():
                    original = _read(directory, name)
                    _verify(original, row['sha256'], row['bytes'], name)
                    if json.loads(original) != reconstructed:
                        raise ValueError(f'logical summary differs from original: {name}')
                declarations += len(domains)
            continue
        for key in ('files', 'parts', 'receipts'):
            rows = obj.get(key, [])
            if not isinstance(rows, list):
                continue
            for row in rows:
                name, sha, size = _declared_file(row)
                if (directory/name).is_file():
                    _verify(_read(directory, name), sha, size, name)
                elif sharded.get(name) != (sha, size):
                    raise ValueError(f'missing declared evidence: {name} in {p.name}')
                if 'raw_sha256' in row and 'raw_bytes' in row:
                    packed = (_read(directory, name) if (directory/name).is_file() else
                              b''.join(_read(directory, part) for part in shard_rows[name]))
                    raw = lzma.decompress(packed)
                    _verify(raw, row['raw_sha256'], row['raw_bytes'], name + ':raw')
                declarations += 1
        # These manifests also promise exact reconstruction of full logical
        # values. A hash of compressed fragments alone does not establish this.
        if obj.get('format') == 'BLUE-native-typed-dedup-shards-v1':
            from .native_receipt_shards import rebuild
            rebuild(p)
        if obj.get('format') == 'BLUE-native-chart-shards-v1':
            from .native_chart_probe import unpack_receipt, canonical_receipt_sha
            packed = b''.join(_read(directory, row['path']) for row in obj['parts'])
            _verify(packed, obj['packed_sha256'], obj['packed_nbytes'], p.name)
            data = unpack_receipt(json.loads(lzma.decompress(packed)))
            if canonical_receipt_sha(data) != obj['logical_data_canonical_sha256']:
                raise ValueError(f'logical reconstruction mismatch: {p.name}')
        if obj.get('format') == 'BLUE-adaptive-path-seed-receipts-v1':
            from .benchmark_adaptive_path import rebuild_evidence
            with tempfile.TemporaryDirectory() as tmp:
                rebuild_evidence(p, Path(tmp)/'reconstructed.json')
        if obj.get('format') == 'seedwise-json-xz-v1':
            from .benchmark_hkb_adaptive_path import rebuild_receipts
            rebuild_receipts(p, None)
        if 'canonical_logical_sha256' in obj and 'case_file_order' in obj:
            from .split_native_query_evidence import verify
            verify(p)
        if 'canonical_logical_sha' in obj and 'held_order' in obj:
            allowed = {_declared_file(row)[0] for row in obj['parts']}
            if obj['header'] not in allowed or not set(obj['held_order']) <= allowed:
                raise ValueError(f'undeclared summary fragments: {p.name}')
            data = json.loads(_read(directory, obj['header']))
            if 'held' in data:
                raise ValueError('held rows already present in summary header')
            data['held'] = [json.loads(_read(directory, name)) for name in obj['held_order']]
            raw = json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
            if _sha(raw) != obj['canonical_logical_sha']:
                raise ValueError(f'summary reconstruction mismatch: {p.name}')
            original = obj['full_local_summary']
            if (directory/_safe(original['file'])).is_file():
                packed = _read(directory, original['file'])
                _verify(packed, original['sha256'], original['bytes'], original['file'])
                if json.loads(packed) != data:
                    raise ValueError(f'original summary differs from parts: {p.name}')
    ledger = json.loads((directory/'cycle_ledger.json').read_bytes())
    ticks = [row['ticks'] for row in ledger['physical_runs']]
    ids = [row['id'] for row in ledger['physical_runs']]
    if len(ids) != len(set(ids)) or any(type(t) != int or t < 0 for t in ticks):
        raise ValueError('invalid or duplicate physical execution entry')
    if sum(ticks) != ledger['distinct_verified_physical_ticks']:
        raise ValueError('physical tick ledger inconsistent')
    return {'latest_stage_files': len(latest), 'stage_manifests': len(stages),
            'logical_byte_streams': len(sharded), 'evidence_declarations': declarations,
            'distinct_verified_physical_ticks': sum(ticks)}


def verify_tests():
    suite = unittest.TestSuite()
    functions = []
    for p in sorted(HERE.glob('test_*.py')):
        mod = importlib.import_module(PKG + '.' + p.stem)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(mod))
        functions.extend((p.stem, name, fn)
                         for name, fn in inspect.getmembers(mod, inspect.isfunction)
                         if name.startswith('test_') and fn.__module__ == mod.__name__)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError('unittest failures')
    for name, member, fn in functions:
        if inspect.signature(fn).parameters:
            raise ValueError(f'plain test requires fixture: {name}.{member}')
        fn()
    return {'unittest': result.testsRun, 'plain': len(functions),
            'total': result.testsRun + len(functions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-dir', type=Path, default=HERE)
    parser.add_argument('--skip-evidence', action='store_true')
    parser.add_argument('--skip-tests', action='store_true')
    args = parser.parse_args()
    if args.skip_evidence and args.skip_tests:
        parser.error('at least one verification required')
    result = {}
    if not args.skip_evidence:
        result['evidence'] = verify_evidence(args.evidence_dir)
    if not args.skip_tests:
        result['regression'] = verify_tests()
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

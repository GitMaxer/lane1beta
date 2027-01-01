"""Current UKC orchestration for independently pinned historical components.

The original smoke.py is a byte-pinned consumer of HMT7/HMT12 source reviews.
Keep its complete named suite inventory and execution logic unchanged, but give
its six archived native component suites the Wave12 runtime they require.
Workspace runtime checks and the separate current-source qualification jobs
are not redirected. Historical component success never admits current source.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import struct
import sys

import smoke

ROOT = smoke.ROOT
BASE = smoke.BASE
PURE = smoke.PURE + (('native-source-scope-contract', BASE/'global_merge', 'test_smoke_source_scope.py'),)
NATIVE = smoke.NATIVE
WAVE4 = smoke.WAVE4
HISTORICAL_NATIVE_SUITES = frozenset({
    'purple-p18-hardened', 'blue04-native-credit', 'source-margin-credit',
    'blue-hardened-credit', 'blue-phase-credit', 'purple-p27-wave4',
})
HISTORICAL_NATIVE_REF = '68afe63bb39dbf103883fd277a3244ce8cdf4de4'
HISTORICAL_NATIVE_SHA = '87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
HISTORICAL_NATIVE_FILES = 233


def native_package_sha256(root):
    """Reproduce trainer_handoff's typed data_sha256 for str->str digests.

    Verify bytes without importing the potentially unqualified package.
    """
    package = root / 'ziwago'
    files = {path.relative_to(package).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(package.rglob('*.py'))}

    def put(h, tag, raw):
        h.update(tag); h.update(struct.pack('>Q', len(raw))); h.update(raw)

    def key_digest(key):
        h = hashlib.sha256(); put(h, b's', key.encode('utf-8')); return h.digest()

    h = hashlib.sha256(b'ziwago.trainer-handoff.data.v1\0')
    put(h, b'd', struct.pack('>Q', len(files)))
    for key in sorted(files, key=key_digest):
        put(h, b's', key.encode('utf-8')); put(h, b's', files[key].encode('utf-8'))
    return h.hexdigest(), len(files)


def qualify_historical_runtime(root):
    if root is None or native_package_sha256(root) != (HISTORICAL_NATIVE_SHA, HISTORICAL_NATIVE_FILES):
        raise RuntimeError('exact historical native package required for pinned component suites')
    return root.resolve()


@contextlib.contextmanager
def historical_fixture(enabled):
    # The original historical flat witness path remains intact and rigorously
    # checked by the old smoke context manager. Its local fallback contains
    # only a copied flat.py; that fallback is usable for native tests solely
    # if the workspace itself contains the exact historical runtime package.
    with smoke.pinned_native_fixture(enabled):
        if not enabled:
            yield None
        else:
            candidate = BASE/'source/main'
            if native_package_sha256(candidate) == (HISTORICAL_NATIVE_SHA, HISTORICAL_NATIVE_FILES):
                yield candidate
            elif native_package_sha256(ROOT) == (HISTORICAL_NATIVE_SHA, HISTORICAL_NATIVE_FILES):
                yield ROOT
            else:
                raise RuntimeError('exact historical native package required for pinned component suites')


def suite_shared_paths(name, historical, workspace):
    if name in HISTORICAL_NATIVE_SUITES:
        return (historical, *workspace)
    return workspace


def run(suites, historical_source=None):
    if any(name in HISTORICAL_NATIVE_SUITES for name, _, _ in suites):
        historical_source = qualify_historical_runtime(historical_source)
    rows = []
    workspace = smoke.SHARED
    try:
        for suite in suites:
            name = suite[0]
            historical = name in HISTORICAL_NATIVE_SUITES
            scope = 'historical_reviewed_runtime' if historical else 'workspace'
            # Original runner computes suite-local dependencies and invokes a
            # fresh interpreter; the native package is before the workspace
            # root only for the six archived components. Keep the archived
            # runner byte-identical and always restore its path tuple.
            smoke.SHARED = suite_shared_paths(name, historical_source, workspace)
            if historical:
                print(f'{name}: historical component runtime {HISTORICAL_NATIVE_REF}', flush=True)
            result = smoke.run((suite,))
            if len(result) != 1 or result[0]['suite'] != name:
                raise RuntimeError('unexpected named smoke receipt')
            row = dict(result[0], source_scope=scope)
            if historical:
                row.update(historical_native_ref=HISTORICAL_NATIVE_REF,
                           historical_native_sha256=HISTORICAL_NATIVE_SHA,
                           historical_native_files=HISTORICAL_NATIVE_FILES)
            rows.append(row)
    finally:
        smoke.SHARED = workspace
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--group', choices=('pure','native','wave4','all'), default='pure')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    suites = PURE if args.group == 'pure' else NATIVE if args.group == 'native' else WAVE4 if args.group == 'wave4' else PURE + NATIVE
    with historical_fixture(args.group != 'pure') as historical_source:
        rows = run(suites, historical_source)
    status = all(row['passed'] for row in rows)
    import numpy
    versions = {'python': sys.version.split()[0], 'numpy': numpy.__version__}
    if args.group != 'pure':
        import torch
        versions['torch'] = torch.__version__
    data = dict(status='PASS' if status else 'FAIL', group=args.group,
                versions=versions, suites=rows, tests=sum(row['tests'] for row in rows),
                native_owner_training=False, release_permitted=False,
                current_native_qualification=False)
    print(json.dumps(data, indent=2, sort_keys=True))
    if args.out:
        with args.out.open('x') as out:
            json.dump(data, out, indent=2, sort_keys=True); out.write('\n')
    raise SystemExit(0 if status else 1)


if __name__ == '__main__':
    main()

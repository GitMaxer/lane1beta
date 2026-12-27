"""Only the detached reference CLI is promoted; owner-scoped trials remain in research."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .cam_suite import run_reference_suite


def main(argv=None):
    p = argparse.ArgumentParser(description='Detached CAM reference diagnostics; no live installation')
    sub = p.add_subparsers(dest='command', required=True)
    refs = sub.add_parser('references')
    refs.add_argument('--seed', type=int, default=20261227)
    refs.add_argument('--out', type=Path)
    a = p.parse_args(argv)
    if a.out is not None and (a.out.exists() or a.out.is_symlink()):
        p.error('Refusing to overwrite an existing report')
    report = run_reference_suite(a.seed)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if a.out is None:
        print(text)
    else:
        with a.out.open('x', encoding='utf-8') as f:
            f.write(text + '\n')
        print(f'{report["status"]}: report saved')


if __name__ == '__main__':
    main()

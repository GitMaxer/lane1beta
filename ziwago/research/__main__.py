"""Explicit CLI for the CAM research portfolio. Importing it does no work."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _factory(spec):
    module, sep, name=spec.partition(':')
    if not sep or not module or not name or ':' in name:raise ValueError('Use a trusted local module:factory')
    factory=getattr(importlib.import_module(module),name)
    if not callable(factory):raise ValueError('Receiver factory must be callable')
    return factory


def main(argv=None):
    p=argparse.ArgumentParser(description='CAM-Flat / CAM-Dynamics research, no live installation')
    sub=p.add_subparsers(dest='command',required=True)
    refs=sub.add_parser('references',help='Run the bounded deterministic NumPy reference portfolio')
    refs.add_argument('--seed',type=int,default=20261227);refs.add_argument('--out',type=Path)
    n=sub.add_parser('native',help='Explicit same-anchor, disposable native A/B diagnostic (private local data only)')
    n.add_argument('--factory',required=True,help='Trusted local Python module:paused_receiver_factory')
    n.add_argument('--anchor',required=True,type=Path);n.add_argument('--anchor-receipt',required=True,type=Path)
    n.add_argument('--cases',required=True,type=Path,help='JSON: capture, generation, policies; independently held-out families')
    n.add_argument('--disposable',action='store_true',required=True);n.add_argument('--out',required=True,type=Path)
    n.add_argument('--positions',type=int,default=256);n.add_argument('--tokens',type=int,default=16)
    n.add_argument('--physical-ticks',type=int,default=16384);n.add_argument('--seconds',type=float,default=300.)
    a=p.parse_args(argv)
    if a.out is not None and (a.out.exists() or a.out.is_symlink()):p.error('Refusing to overwrite an existing report')
    if a.command=='references':
        from .cam_suite import run_reference_suite
        report=run_reference_suite(a.seed)
    else:
        from .cam_policy import CAMPolicy
        from .cam_native import run_native_cam_comparison
        from ziwago.organism.native_replay_capture import NativeReplayCase
        from ziwago.evaluation.native_generation_probe import GenerationCase
        config=_json(a.cases)
        if set(config)!={'capture','generation','policies'}:p.error('Invalid CAM case manifest fields')
        capture=[NativeReplayCase(**{**x,'acceptable_responses':tuple(x['acceptable_responses']) if x.get('acceptable_responses') is not None else None}) for x in config['capture']]
        generation=[GenerationCase(**{**x,'accepted':tuple(x['accepted'])}) for x in config['generation']]
        policies={k:CAMPolicy(**v) for k,v in config['policies'].items()}
        core=_factory(a.factory)()
        report=run_native_cam_comparison(core,capture,generation,anchor_path=a.anchor,anchor_receipt=_json(a.anchor_receipt),
            policies=policies,disposable=a.disposable,max_positions=a.positions,max_tokens=a.tokens,
            max_physical_ticks=a.physical_ticks,max_seconds=a.seconds)
    text=json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)
    if a.out is None:print(text)
    else:
        # Never overwrite an existing report or follow a replaced path.
        with a.out.open('x',encoding='utf-8') as f:f.write(text+'\n')
        print(f'{report["status"]}: report saved')


if __name__=='__main__':main()

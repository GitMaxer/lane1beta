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
    n.add_argument('--calibration-model',type=Path,help='Private fitted reliability artifact bound to exact state/source')
    n.add_argument('--factorial-summary',action='store_true',help='Require baseline/ca3_only/cue_only/combined and summarize paired family effects')
    w=sub.add_parser('stepwise',help='Exact same-target-state source-off data capture, no live installation')
    w.add_argument('--factory',required=True);w.add_argument('--anchor',required=True,type=Path);w.add_argument('--anchor-receipt',required=True,type=Path)
    w.add_argument('--cases',required=True,type=Path,help='JSON array of declared train/dev NativeReplayCase rows')
    w.add_argument('--disposable',action='store_true',required=True);w.add_argument('--out',required=True,type=Path)
    w.add_argument('--positions',type=int,default=128);w.add_argument('--physical-ticks',type=int,default=32768);w.add_argument('--seconds',type=float,default=300.)
    fit=sub.add_parser('calibrate',help='Fit detached train-only source reliability; held-out dev admission')
    fit.add_argument('--pairs',required=True,type=Path);fit.add_argument('--split',required=True,type=Path,help='JSON train, dev, reserve semantic families')
    fit.add_argument('--l2',type=float,default=.1);fit.add_argument('--out',required=True,type=Path)
    delivery=sub.add_parser('delivery',help='Exact anchor onset/dwell frontier with raw free and historical teacher diagnostics')
    delivery.add_argument('--factory',required=True);delivery.add_argument('--anchor',required=True,type=Path);delivery.add_argument('--anchor-receipt',required=True,type=Path)
    delivery.add_argument('--cases',required=True,type=Path,help='JSON array of declared GenerationCase rows; first accepted answer is canonical')
    delivery.add_argument('--disposable',action='store_true',required=True);delivery.add_argument('--out',required=True,type=Path)
    delivery.add_argument('--caps',nargs='+',type=int,default=[0,1,2,4]);delivery.add_argument('--tokens',type=int,default=16)
    delivery.add_argument('--physical-ticks',type=int,default=16384);delivery.add_argument('--seconds',type=float,default=300.)
    quiet=sub.add_parser('quiet',help='Exact anchor native zero-sensory settlement and paired fast-state controls (no live installation)')
    quiet.add_argument('--factory',required=True);quiet.add_argument('--anchor',required=True,type=Path);quiet.add_argument('--anchor-receipt',required=True,type=Path)
    quiet.add_argument('--cases',required=True,type=Path,help='JSON declared GenerationCase array')
    quiet.add_argument('--disposable',action='store_true',required=True);quiet.add_argument('--out',required=True,type=Path)
    quiet.add_argument('--ticks',nargs='+',type=int,default=[0,1,2,4,8,16,24]);quiet.add_argument('--adaptive-cap',type=int,default=8)
    quiet.add_argument('--refractory-target',type=float,default=.10);quiet.add_argument('--no-counterfactuals',action='store_true')
    quiet.add_argument('--tokens',type=int,default=16);quiet.add_argument('--physical-ticks',type=int,default=16384);quiet.add_argument('--seconds',type=float,default=300.)
    pre=sub.add_parser('preflight',help='Static metadata-only checkpoint/host screen; no native load or G3 acceptance')
    pre.add_argument('--checkpoint',required=True,type=Path)
    pre.add_argument('--expected-sha256',required=True)
    pre.add_argument('--expected-tokenizer-sha256',required=True)
    pre.add_argument('--expected-source-sha256',required=True)
    pre.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    pre.add_argument('--gpu-index',type=int,default=0)
    pre.add_argument('--out',required=True,type=Path)
    a=p.parse_args(argv)
    if a.out is not None and (a.out.exists() or a.out.is_symlink()):p.error('Refusing to overwrite an existing report')
    if a.command=='preflight':
        from .cam_preflight import preflight_checkpoint
        report=preflight_checkpoint(a.checkpoint,expected_sha256=a.expected_sha256,
            expected_tokenizer_sha256=a.expected_tokenizer_sha256,expected_source_sha256=a.expected_source_sha256,
            planned_device=a.device,gpu_index=a.gpu_index)
    elif a.command=='references':
        from .cam_suite import run_reference_suite
        report=run_reference_suite(a.seed)
    elif a.command=='stepwise':
        from .cam_stepwise import capture_cam_source_pairs
        from ziwago.organism.native_replay_capture import NativeReplayCase
        capture=[NativeReplayCase(**{**x,'acceptable_responses':tuple(x['acceptable_responses']) if x.get('acceptable_responses') is not None else None}) for x in _json(a.cases)]
        core=_factory(a.factory)()
        report=capture_cam_source_pairs(core,capture,anchor_path=a.anchor,anchor_receipt=_json(a.anchor_receipt),
            disposable=a.disposable,max_positions=a.positions,max_physical_ticks=a.physical_ticks,max_seconds=a.seconds)
    elif a.command=='quiet':
        from .cam_quiet_frontier import run_quiet_frontier
        from ziwago.evaluation.native_generation_probe import GenerationCase
        cases=[GenerationCase(**{**x,'accepted':tuple(x['accepted'])}) for x in _json(a.cases)]
        core=_factory(a.factory)()
        report=run_quiet_frontier(core,cases,anchor_path=a.anchor,anchor_receipt=_json(a.anchor_receipt),disposable=a.disposable,
              fixed_ticks=a.ticks,adaptive_cap=a.adaptive_cap,refractory_target=a.refractory_target,
              counterfactuals=not a.no_counterfactuals,max_tokens=a.tokens,max_physical_ticks=a.physical_ticks,max_seconds=a.seconds)
    elif a.command=='delivery':
        from .cam_delivery_frontier import run_delivery_frontier
        from ziwago.evaluation.native_generation_probe import GenerationCase
        cases=[GenerationCase(**{**x,'accepted':tuple(x['accepted'])}) for x in _json(a.cases)]
        core=_factory(a.factory)()
        report=run_delivery_frontier(core,cases,anchor_path=a.anchor,anchor_receipt=_json(a.anchor_receipt),
              disposable=a.disposable,dwell_caps=a.caps,max_tokens=a.tokens,max_physical_ticks=a.physical_ticks,max_seconds=a.seconds)
    elif a.command=='calibrate':
        from .cam_calibration import fit_source_reliability
        captured,split=_json(a.pairs),_json(a.split)
        if captured.get('schema')!='ziwago.cam_source_pair_capture.v1' or captured.get('anchor_restored') is not True:p.error('Require verified stepwise capture report')
        if set(split)!={'train','dev','reserve'}:p.error('Require declared family partitions')
        model=fit_source_reliability(captured['source_reliability_pairs'],source_anchor_sha256=captured['source_anchor_sha256'],
              train_families=split['train'],dev_families=split['dev'],reserve_families=split['reserve'],l2=a.l2)
        with a.out.open('x',encoding='utf-8') as f:f.write(model.to_json()+'\n')
        print(f'{model.status}: calibration artifact saved; production gate remains disabled')
        return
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
        calibration=None
        if a.calibration_model is not None:
            from .cam_calibration import ReliabilityCalibration
            calibration=ReliabilityCalibration.from_json(a.calibration_model.read_text(encoding='utf-8'))
        report=run_native_cam_comparison(core,capture,generation,anchor_path=a.anchor,anchor_receipt=_json(a.anchor_receipt),
            policies=policies,disposable=a.disposable,max_positions=a.positions,max_tokens=a.tokens,
            max_physical_ticks=a.physical_ticks,max_seconds=a.seconds,learned_calibration=calibration)
        if a.factorial_summary:
            from .cam_factorial import summarize_factorial
            report['factorial']=summarize_factorial(report)
    text=json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)
    if a.out is None:print(text)
    else:
        # Never overwrite an existing report or follow a replaced path.
        with a.out.open('x',encoding='utf-8') as f:f.write(text+'\n')
        print(f'{report["status"]}: report saved')


if __name__=='__main__':main()

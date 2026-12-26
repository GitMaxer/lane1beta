#!/usr/bin/env python3
"""Explicit private same-recipient Wave15 F0-off/on experiment.

Default is exact-anchor and case-plan preflight only. No live install, heldout
adaptation, blind reserve, remote upload or automatic GPU selection.
"""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
import argparse,hashlib,importlib,json,sys,os
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trace_anchor import save_trace_anchor,preflight_trace_anchor
from ziwago.cognition.language.trace_corpus import load_compiled
from ziwago.cortex.trace_frozen_replay import FrozenReplayConfig
from ziwago.evaluation.matched_f0_native_pilot import cases_from_compiled,run_matched_f0_native_pilot


def digest(x):
    if len(x)!=64 or any(c not in '0123456789abcdef' for c in x):raise argparse.ArgumentTypeError('Exact SHA-256 required')
    return x


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receiver-factory',required=True,help='Local module:callable for actual paused recipient')
    p.add_argument('--receiver-sha256',required=True,type=digest)
    p.add_argument('--corpus',required=True,type=Path);p.add_argument('--corpus-sha256',required=True,type=digest)
    p.add_argument('--case-plan-json',required=True,type=Path,help='Private explicit train_keys/dev_keys JSON')
    p.add_argument('--case-plan-sha256',required=True,type=digest)
    p.add_argument('--out',required=True,type=Path,help='New private directory, includes source runtime and case outputs')
    p.add_argument('--run-pilot',action='store_true');p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--train-positions',type=int,default=256);p.add_argument('--dev-positions',type=int,default=128)
    p.add_argument('--epochs',type=int,default=1);p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--fit-seconds',type=float,default=120.);p.add_argument('--capture-seconds',type=float,default=300.)
    p.add_argument('--eval-seconds',type=float,default=600.);p.add_argument('--capture-ticks',type=int,default=65536)
    p.add_argument('--eval-ticks',type=int,default=100000);p.add_argument('--max-tokens',type=int,default=32)
    p.add_argument('--continue-weight',type=float,default=.1);p.add_argument('--stop-weight',type=float,default=.05)
    p.add_argument('--chunk',type=int,default=4096);p.add_argument('--rank-cache-bytes',type=int,default=64*1024*1024)
    a=p.parse_args()
    if a.device=='cuda' and not a.run_pilot:p.error('CUDA requires explicit --run-pilot')
    module,sep,name=a.receiver_factory.partition(':')
    if not sep or not module or not name:p.error('receiver-factory must be module:callable')
    raw=a.case_plan_json.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=a.case_plan_sha256:p.error('Case plan file digest mismatch')
    plan=json.loads(raw)
    if not isinstance(plan,dict) or set(plan)!={'train_keys','dev_keys'}:p.error('Explicit train/dev case keys required')
    cfg=FrozenReplayConfig(max_train_positions=a.train_positions,max_dev_positions=a.dev_positions,epochs=a.epochs,
                batch_size=a.batch_size,max_seconds=a.fit_seconds,chunk=a.chunk,rank_cache_bytes=a.rank_cache_bytes)
    cfg.validate()
    a.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    if os.name=='posix':a.out.chmod(0o700)
    core=None
    with (a.out/'PRIVATE_pilot.jsonl').open('x') as log:
        def emit(row):
            line=json.dumps(row,ensure_ascii=False,allow_nan=False);log.write(line+'\n');log.flush()
            # Do not echo private prompts or native answers to remote job logs.
            print(json.dumps({k:row[k] for k in ('stage','arm','status') if k in row}),flush=True)
        try:
            core=getattr(importlib.import_module(module),name)()
            src=export_native_bundle(core)
            if src['original']['runtime_sha256']!=a.receiver_sha256:raise ValueError('Receiver is not the selected exact source')
            del src
            corpus=load_compiled(a.corpus,expected_tokenizer_sha256=core.tokenizer_sha256,expected_records_sha256=a.corpus_sha256)
            train,dev,case_sha=cases_from_compiled(core,corpus,expected_records_sha256=a.corpus_sha256,**plan)
            anchor=a.out/'PRIVATE_runtime_anchor.pt';receipt=save_trace_anchor(core,anchor)
            proof=preflight_trace_anchor(core,anchor,receipt)
            if proof['status']!='EXACT_ANCHOR_VERIFIED':raise ValueError('Exact anchor preflight failed')
            (a.out/'PRIVATE_anchor_receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False))
            emit({'stage':'preflight_complete','status':proof['status'],'cases_sha256':case_sha,'train_cases':len(train),'dev_cases':len(dev)})
            if not a.run_pilot:return
            report,candidates=run_matched_f0_native_pilot(core,train,dev,expected_cases_sha256=case_sha,anchor_path=anchor,anchor_receipt=receipt,
                config=cfg,continue_weight=a.continue_weight,stop_weight=a.stop_weight,
                max_capture_ticks=a.capture_ticks,max_capture_seconds=a.capture_seconds,max_eval_ticks=a.eval_ticks,max_eval_seconds=a.eval_seconds,
                max_tokens=a.max_tokens,device=a.device,disposable=True,emit=emit)
            (a.out/'PRIVATE_report_NOT_ACCEPTED.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))
            for arm,candidate in candidates.items():
                tmp=a.out/f'PRIVATE_{arm}_NOT_ACCEPTED.pt.tmp'
                with tmp.open('xb') as f:torch.save(candidate,f);f.flush();os.fsync(f.fileno())
                tmp.replace(a.out/f'PRIVATE_{arm}_NOT_ACCEPTED.pt')
            emit({'stage':'complete','status':'NOT_ACCEPTED','x':None})
        except Exception as exc:
            emit({'stage':'blocked','error_type':type(exc).__name__,'error':str(exc)})
            raise
        finally:
            if core is not None and callable(getattr(core,'close',None)):core.close()
if __name__=='__main__':main()

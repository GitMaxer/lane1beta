#!/usr/bin/env python3
"""TRACE-FIRST private recipient preflight and opt-in external research fit.

Default is exact checkpoint preflight ONLY. No mass training, no seed-based
construction, no GPU requested, no staging/acceptance. The explicitly chosen
local factory must load the actual paused recipient and exact tokenizer.
The output folder contains PRIVATE runtime state; never publish it.
"""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
import argparse, importlib, json, os, sys
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trace_anchor import save_trace_anchor, preflight_trace_anchor
from ziwago.cognition.language.trace_corpus import load_compiled, CurriculumCandidate
from ziwago.cortex.trace_first_trainer import TraceFitConfig, fit_trace_first


def _digest(x):
    if len(x)!=64 or any(c not in '0123456789abcdef' for c in x):raise argparse.ArgumentTypeError('Exact lowercase SHA-256 required')
    return x


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receiver-factory',required=True,help='Local module:callable; actual paused recipient')
    p.add_argument('--receiver-sha256',required=True,type=_digest)
    p.add_argument('--corpus',required=True,type=Path);p.add_argument('--corpus-sha256',required=True,type=_digest)
    p.add_argument('--out',required=True,type=Path,help='New private directory; includes complete runtime anchor')
    p.add_argument('--run-fit',action='store_true',help='Explicitly request external fit after preflight')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--positions',type=int,default=2048);p.add_argument('--seconds',type=float,default=120.)
    p.add_argument('--dev-positions',type=int,default=1024)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--sequence-length',type=int,default=32)
    p.add_argument('--context-tokens',type=int,default=128);p.add_argument('--groups',type=int,default=64)
    p.add_argument('--scale-start',type=float,default=8.);p.add_argument('--scale-end',type=float,default=1.)
    p.add_argument('--scope',choices=('full','decoder_only','dynamics_only'),default='full')
    p.add_argument('--eos-diagnostics',action='store_true')
    p.add_argument('--eos-continue-weight',type=float,default=0.)
    p.add_argument('--eos-stop-weight',type=float,default=0.)
    p.add_argument('--eos-margin',type=float,default=.1)
    p.add_argument('--strict-exposure',action='store_true',help='Require all-zone exposure in successful alignment updates')
    p.add_argument('--trim-trailing-pad',action='store_true',help='Trim only the common invalid trailing suffix before external recurrence')
    p.add_argument('--chunk',type=int,default=4096,help='Exact full-vocabulary CE tile width')
    p.add_argument('--rank-cache-bytes',type=int,default=64*1024*1024,help='Bounded exact metric cache; 0 replays GEMMs')
    p.add_argument('--annotated-oracle-input',action='store_true',help='Explicit annotation-assisted arm, NOT autonomous role extraction')
    p.add_argument('--protection',type=Path,help='Private anchor-pinned weights_only torch artifact with linear protected directions')
    p.add_argument('--calibration',type=Path,help='Private anchor-bound train-only native afferents/read/rates capture')
    p.add_argument('--curriculum-json',type=Path,help='Explicit train-only candidate arrays and budget options')
    a=p.parse_args()
    if a.device=='cuda' and not a.run_fit:p.error('CUDA requires explicit --run-fit')
    if a.run_fit and a.strict_exposure and not a.calibration:p.error('Strict exposure requires explicit --calibration')
    module,sep,name=a.receiver_factory.partition(':')
    if not sep or not module or not name:p.error('receiver-factory must be module:callable')
    cfg=TraceFitConfig(max_positions=a.positions,max_seconds=a.seconds,max_dev_positions=a.dev_positions,batch_size=a.batch_size,
         sequence_length=a.sequence_length,context_tokens=a.context_tokens,groups=a.groups,scale_start=a.scale_start,
         scale_end=a.scale_end,scope=a.scope,annotated_input=a.annotated_oracle_input,
         eos_diagnostics=a.eos_diagnostics,eos_continue_weight=a.eos_continue_weight,eos_stop_weight=a.eos_stop_weight,
         eos_margin=a.eos_margin,strict_exposure=a.strict_exposure,trim_trailing_pad=a.trim_trailing_pad,chunk=a.chunk,rank_cache_bytes=a.rank_cache_bytes);cfg.validate()
    a.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    if os.name=='posix':a.out.chmod(0o700)
    with (a.out/'trace_first_report.jsonl').open('x',encoding='utf-8') as log:
        def emit(row):
            line=json.dumps(row,ensure_ascii=False,allow_nan=False);log.write(line+'\n');log.flush()
            print(line,flush=True)
        core=None
        try:
            core=getattr(importlib.import_module(module),name)()
            export=export_native_bundle(core)
            if export['original']['runtime_sha256']!=a.receiver_sha256:raise ValueError('Receiver is not the selected paused original')
            if export['original']['binding_slice']!=[128,384]:raise ValueError('Receiver has incompatible native role binding layout')
            ids=list(core.spiking_language_loop.token_ids)
            if len(ids)!=50257 or set(ids)!=set(range(50257)) or core.spiking_language_loop.token_to_col!={v:i for i,v in enumerate(ids)}:
                raise ValueError('Full native vocabulary must be registered before anchor creation')
            del export
            corpus=load_compiled(a.corpus,expected_tokenizer_sha256=core.tokenizer_sha256,expected_records_sha256=a.corpus_sha256)
            anchor=a.out/'PRIVATE_runtime_anchor.pt';receipt=save_trace_anchor(core,anchor)
            with (a.out/'PRIVATE_anchor_receipt.json').open('x') as out:json.dump(receipt,out,indent=2,allow_nan=False)
            if not a.run_fit:
                proof=preflight_trace_anchor(core,anchor,receipt)
                emit({'stage':'preflight_complete','status':proof['status'],'anchor_verified':True,'fit_executed':False,'actual_native_ticks':0,'x':None})
                return
            protection=torch.load(a.protection,map_location='cpu',weights_only=True) if a.protection else None
            calibration=torch.load(a.calibration,map_location='cpu',weights_only=True) if a.calibration else None
            curriculum=None
            if a.curriculum_json:
                raw=json.loads(a.curriculum_json.read_text(encoding='utf-8'))
                if set(raw)!={'candidates','options'}:raise ValueError('Invalid curriculum JSON')
                curriculum={'candidates':[CurriculumCandidate(**row) for row in raw['candidates']],'options':raw['options']}
            source,candidate,_=fit_trace_first(core,corpus,anchor_path=anchor,anchor_receipt=receipt,config=cfg,device=a.device,protection=protection,calibration=calibration,curriculum=curriculum,emit=emit)
            for filename,obj in (('native_source_export.pt',source),('native_candidate_NOT_ACCEPTED.pt',candidate)):
                tmp=a.out/(filename+'.tmp')
                with tmp.open('xb') as f:torch.save(obj,f);f.flush();os.fsync(f.fileno())
                tmp.replace(a.out/filename)
            emit({'stage':'complete','status':'NOT_ACCEPTED','bundle_sha256':candidate['bundle_sha256'],'x':None})
        except Exception as exc:
            emit({'stage':'blocked','error_type':type(exc).__name__,'error':str(exc)})
            raise
        finally:
            if core is not None and callable(getattr(core,'close',None)):core.close()

if __name__=='__main__':main()

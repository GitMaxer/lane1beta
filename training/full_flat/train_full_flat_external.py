#!/usr/bin/env python3
"""Train the existing Flat receiver; no lab fallback and no implicit imports.

The explicitly supplied local factory returns the initialized, paused Flat
with its full original vocabulary. It must not start a live tick thread.
This CLI never reconstructs an organism by seed or activates a candidate.
"""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
import argparse
import importlib
import json
import sys

import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from ziwago.cortex.full_flat_trainer import FlatFitConfig, fit_full_flat
from ziwago.organism.native_slot_bundle import export_native_bundle


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receiver-factory",required=True,
        help="Explicit local Python module:callable that loads the original paused Flat")
    parser.add_argument("--receiver-sha256",required=True,
        help="Exact intended paused runtime SHA-256 from export_native_bundle")
    parser.add_argument("--corpus",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    parser.add_argument("--groups",type=int,default=64)
    parser.add_argument("--batch-size",type=int,default=16)
    parser.add_argument("--sequence-length",type=int,default=64)
    parser.add_argument("--target-positions",type=int,default=20_000_000)
    parser.add_argument("--max-seconds",type=float,default=9000)
    parser.add_argument("--backend",choices=("dense_amp","exact_chunked"),default="dense_amp")
    parser.add_argument("--chunk",type=int,default=4096)
    parser.add_argument("--context-tokens",type=int,default=0)
    parser.add_argument("--recurrent-backend",choices=("factorized","composed"),default="factorized")
    parser.add_argument("--recompute-recurrence",action="store_true")
    parser.add_argument("--alignment-mode",choices=("uniform","balanced_zone"),default="uniform")
    parser.add_argument("--lr",type=float,default=.002)
    parser.add_argument("--train-scale",type=float,default=8.)
    parser.add_argument("--trainer-seed",type=int,default=42)
    parser.add_argument("--calibration",type=Path,help="Optional local weights_only sparse fit traces")
    args=parser.parse_args()
    config=FlatFitConfig(groups=args.groups,batch_size=args.batch_size,
        sequence_length=args.sequence_length,target_positions=args.target_positions,
        max_seconds=args.max_seconds,backend=args.backend,chunk=args.chunk,
        lr=args.lr,train_scale=args.train_scale,trainer_seed=args.trainer_seed,
        context_tokens=args.context_tokens,recurrent_backend=args.recurrent_backend,
        recompute_recurrence=args.recompute_recurrence,alignment_mode=args.alignment_mode)
    config.validate()
    if len(args.receiver_sha256)!=64 or any(c not in "0123456789abcdef" for c in args.receiver_sha256):
        parser.error("receiver-sha256 must be an exact lowercase digest")
    module,sep,name=args.receiver_factory.partition(":")
    if not sep or not module or not name:
        parser.error("receiver-factory must be module:callable")
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/"full_flat_report.jsonl").open("x",encoding="utf-8") as report:
        def emit(row):
            line=json.dumps(row,ensure_ascii=False,allow_nan=False)
            report.write(line+"\n"); report.flush()
            print(line,flush=True)
        core=None
        try:
            core=getattr(importlib.import_module(module),name)()
            anchor=export_native_bundle(core)
            if anchor["original"]["runtime_sha256"]!=args.receiver_sha256:
                raise ValueError("Factory receiver does not match chosen paused original")
            del anchor
            calibration=torch.load(args.calibration,map_location="cpu",weights_only=True) if args.calibration else None
            source,candidate,_=fit_full_flat(core,args.corpus,config=config,
                device=args.device,emit=emit,calibration=calibration)
            for filename,object_ in (("native_source_export.pt",source),
                                     ("native_candidate_NOT_ACCEPTED.pt",candidate)):
                tmp=args.out/(filename+".tmp")
                torch.save(object_,tmp)
                tmp.replace(args.out/filename)
            emit({"stage":"complete","status":"NOT_ACCEPTED","bundle_sha256":candidate["bundle_sha256"],"x":None})
        except Exception as exc:
            emit({"stage":"blocked","error_type":type(exc).__name__,"error":str(exc)})
            raise
        finally:
            if core is not None:
                close=getattr(core,"close",None)
                if callable(close):
                    close()

if __name__=="__main__":
    main()

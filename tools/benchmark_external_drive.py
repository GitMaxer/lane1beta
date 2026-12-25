#!/usr/bin/env python3
"""Bounded real-cortex conductance distillation fixture (CPU only).

Actual cortical GenesisSynapse pathways, synthetic controlled teacher weight
perturbations and event inputs; independent heldout inputs and frozen resource
states. Does not advance a whole-organism tick or measure language/G3.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import torch
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.external_drive_trainer import capture_native_drive,fit_all_zones,_hash
from ziwago.cortex.external_slot_weights import ZONE_SYNAPSES,project_slow_weights


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=20261225)
    p.add_argument('--zones',type=int,default=3);p.add_argument('--width',type=int,default=128)
    p.add_argument('--epochs',type=int,default=80);p.add_argument('--train-groups',type=int,default=6)
    p.add_argument('--lr',type=float,default=.03);args=p.parse_args(argv)
    if not 2<=args.zones<=4 or args.width not in (32,64,128) or not 1<=args.epochs<=150 or not 1<=args.train_groups<=8:
        p.error('fixture limits exceeded')
    t=time.perf_counter(); cortex=SparselyGatedCorticalMoE(n_columns=args.zones,neurons_per_column=args.width,n_in=64,seed=args.seed)
    g=torch.Generator().manual_seed(args.seed+1); zones={};train={};heldout={};digest=hashlib.sha256()
    for i,column in enumerate(cortex.columns):
        zone=f'cortex/{i}';zones[zone]=column;train[zone]={};heldout[zone]={}
        for path in ZONE_SYNAPSES:
            source=getattr(column,path);teacher=copy.deepcopy(source)
            digest.update((zone+path+_hash(source.w_slow)+_hash(source.mask)+_hash(source._mutable_weight_mask())).encode())
            polarity=1 if teacher.cfg.sign=='exc' else -1
            teacher.w_slow.copy_(project_slow_weights(source,source.w_slow+polarity*(.05+.1*torch.rand(source.w_slow.shape,generator=g))))
            def capture(batch):
                teacher.w_fast.copy_(.02*torch.randn(source.w_slow.shape,generator=g));teacher.u_syn.copy_(.5+.5*torch.rand(source.w_slow.shape,generator=g));teacher.stp_gain=.7+float(torch.rand((),generator=g))*.5
                x=torch.randn(batch,source.n_pre,generator=g);x[x.abs()<.3]=0;x[0]=0
                block=max(4,source.block_size);hint=(torch.rand(batch,(source.n_post+block-1)//block,generator=g)>.35).float().repeat_interleave(block,1)[:,:source.n_post]-1.;hint[1]=-1
                return capture_native_drive(teacher,x,hint)
            train[zone][path]=[capture(32) for _ in range(args.train_groups)]
            heldout[zone][path]=[capture(24) for _ in range(2)]
    capture_seconds=time.perf_counter()-t;t=time.perf_counter()
    out=fit_all_zones(zones,train,heldout,receiver_seed=args.seed,receiver_state_fingerprint=digest.hexdigest(),epochs=args.epochs,learning_rate=args.lr,anchor=1e-6)
    elapsed=time.perf_counter()-t; before=[];after=[];max_delta=0.;samples=active=0
    for z in out['reports'].values():
        for receipt in z['paths'].values():
            b=receipt['before']['heldout'];a=receipt['after']['heldout'];before.append(b['mse_all']);after.append(a['mse_all']);max_delta=max(max_delta,a['native_replay_max_abs_delta']);samples+=a['samples'];active+=a['active_samples']
    print(json.dumps({"scope":"synthetic conductance teacher; actual native cortex pathways; no whole-organism BPTT/G3",
        "receiver_seed":args.seed,"zones":args.zones,"width":args.width,"paths":len(before),"capture_seconds":capture_seconds,"fit_and_replay_seconds":elapsed,"heldout_samples":samples,"heldout_active_samples":active,
        "mean_path_heldout_mse_before":sum(before)/len(before),"mean_path_heldout_mse_after":sum(after)/len(after),
        "max_native_replay_delta":max_delta,"all_paths_improved":all(b>a for b,a in zip(before,after)),"reports":out['reports']},indent=2,allow_nan=False));return 0

if __name__=='__main__':raise SystemExit(main())

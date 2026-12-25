#!/usr/bin/env python3
"""Compare predeclared external decoder methods on a fixed native cortex fixture.

The default tiny 2×128 cortex actually runs its native spiking and recurrent
Mesh equations for every example. Stimuli/labels are controlled synthetic
vectors, not language or a full organism. Before every input both cortex and
SLL dynamic states restore one fixed snapshot (same seed). Heldout vectors are
separate perturbations of the same four input prototypes. This measures a
reduced physical encoder/readout task, NOT G3 transfer or corpus performance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import statistics

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import torch
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language.external_readout_methods import METHODS,fit_method
from tools.benchmark_external_readout import score


@torch.no_grad()
def native_capture(seed,classes,train_per_class,heldout_per_class,ticks):
    start=time.perf_counter()
    cortex=SparselyGatedCorticalMoE(n_columns=2,neurons_per_column=128,n_in=64,seed=seed)
    loop=CoincidenceLanguageLoop(cortex,seed=seed)
    loop.ensure_tokens(list(range(100,100+classes)))
    loop.w_projector=torch.nn.functional.normalize(loop.w_projector,dim=0)
    for col in cortex.columns:col.pyr.cfg.stochastic=False
    # Restore a specific state, not just another random organism with this seed.
    snapshot=cortex.export_state_dict(); decoder_snapshot=loop.export_dynamic_state_dict()
    g=torch.Generator().manual_seed(seed+1)
    # Distinct sparse input supports, not labels injected into the decoder.
    prototypes=torch.full((classes,64),.05)
    width=64//classes
    for k in range(classes):prototypes[k,k*width:(k+1)*width]=.5
    spikes=[]; source=loop.w_projector.clone()
    def capture(x):
        cortex.load_state_dict(snapshot);loop.load_dynamic_state_dict(decoder_snapshot)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+2)
            for i in range(ticks):
                out=cortex.step(x[None],learn=False,route_lock_ids=[0,1])
                out.language_onset=i==0
                loop.predict(out,loop.token_ids)
                spikes.append(float(out.zone_spikes.sum()))
        return loop.last_features.clone(), bool(loop.last_spike_nonzero) and bool(loop.last_features.norm()>0)
    a,aa=capture(prototypes[0]);b,bb=capture(prototypes[0]);
    if aa!=bb or not torch.equal(a,b):raise RuntimeError("Fixed-state identical stimulus failed replay parity")
    replay_spikes=spikes[:]; spikes.clear()
    def make(per_class,noise):
        features=[];labels=[];events=[]
        # Distinct RNG draws for disjoint train and heldout examples.
        for k in range(classes):
            for _ in range(per_class):
                x=(prototypes[k]+noise*torch.randn(64,generator=g)).clamp(0,1)
                f,event=capture(x);features.append(f);labels.append(loop.token_ids[k]);events.append(event)
        return torch.stack(features),torch.tensor(labels),torch.tensor(events,dtype=torch.bool)
    train=make(train_per_class,.035); heldout=make(heldout_per_class,.08)
    cortex.load_state_dict(snapshot);loop.load_dynamic_state_dict(decoder_snapshot)
    if not torch.equal(loop.w_projector,source):raise RuntimeError("Readout changed during capture")
    return loop,train,heldout,{"scope":"native 2×128 cortex fixture, synthetic labelled inputs; no full organism/G3",
        "seed":seed,"fixed_snapshot_replay_exact":True,"capture_seconds":time.perf_counter()-start,
        "physical_ticks":len(spikes)+len(replay_spikes),"scored_input_ticks":len(spikes),
        "last_tick_per_input":ticks,"aggregate_spike_density_all_ticks":sum(spikes)/(256*max(1,len(spikes))),
        "burst_ticks_above_5_percent":sum(v/256>.05 for v in spikes),
        "observation":"fixed route both zones, deterministic pyr, no learning/chemistry integration; burst not calibrated"}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=20261225);p.add_argument('--classes',type=int,default=4)
    p.add_argument('--train-per-class',type=int,default=8);p.add_argument('--heldout-per-class',type=int,default=4)
    p.add_argument('--ticks',type=int,default=2);p.add_argument('--epochs',type=int,default=15)
    p.add_argument('--lr',type=float,default=.03);p.add_argument('--ridge',type=float,default=.1)
    p.add_argument('--anchor',type=float,default=.01);p.add_argument('--distill',type=float,default=.1)
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args(argv)
    if not 2<=args.classes<=16 or min(args.train_per_class,args.heldout_per_class,args.ticks)<1 or not 1<=args.repeats<=10:
        p.error('invalid bounded fixture dimensions')
    if (args.train_per_class+args.heldout_per_class)*args.classes*args.ticks>1024:
        p.error('fixture work exceeds 1024 ticks')
    loop,train,heldout,context=native_capture(args.seed,args.classes,args.train_per_class,args.heldout_per_class,args.ticks)
    before={"train":score(loop,loop.w_projector,train),"heldout":score(loop,loop.w_projector,heldout)}
    arms={}
    for arm in METHODS:
        timings=[]; baseline_candidate=None
        for _ in range(args.repeats):
            t=time.perf_counter();candidate=fit_method(arm,loop,*train,epochs=args.epochs,batch_size=len(train[0]),learning_rate=args.lr,
                        anchor_strength=args.anchor,ridge=args.ridge,distill=args.distill,norm_corridor=(1.,1.))
            timings.append(time.perf_counter()-t)
            if baseline_candidate is None:baseline_candidate=candidate.weights.clone()
            elif not torch.equal(baseline_candidate,candidate.weights):
                raise RuntimeError("Repeated same-state fitting produced different weights")
        arms[arm]={"fit_seconds_cold":timings[0],"fit_seconds_repeats":timings,
                   "fit_seconds_warm_median":statistics.median(timings[1:]) if len(timings)>1 else None,
                   "train":score(loop,candidate.weights,train),
                   "heldout":score(loop,candidate.weights,heldout),"recipe":candidate.report}
    print(json.dumps({"capture":context,"before":before,"methods":arms,
        "selection":"no automatic best-candidate selection; all settings predeclared",
        "cost_scope":"feature capture cost separate, no import/warmup measured"},indent=2,allow_nan=False))
    return 0

if __name__=='__main__':raise SystemExit(main())

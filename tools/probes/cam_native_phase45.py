"""Actual native CA3 sequence links across planned discontinuities."""
from __future__ import annotations
import argparse,copy,json
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_ca3_gap import GapPolicy,gap_owner_sha,gap_link_trial
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256


def plan(seed,trajectories=8,steps=4,width=64):
    rng=np.random.default_rng(seed)
    codes=rng.normal(size=(steps,trajectories,width)).astype(np.float32)
    events=[]
    for ordinal in range(steps):
        if ordinal==2:
            for _ in range(40):events.append((False,None,None,rng.normal(size=width).astype(np.float32)))
        # keep order of trajectory stable, matched true physical gaps
        for t in range(trajectories):
            events.append((True,f"path-{t}",ordinal,codes[ordinal,t]))
            events.append((False,None,None,rng.normal(size=width).astype(np.float32)))
    return codes,events


def run(seed,width=64):
    cfg=HippocampusCfg(n_ec=width,n_dg=128,n_ca3=128,ca3_steps=6);initial=Hippocampus(cfg,seed=seed)
    codes,events=plan(seed,width=width)
    schedule=tuple((learn,t,o,data_sha256(torch.from_numpy(x))) for learn,t,o,x in events)
    source=runtime_source_sha256();start=gap_owner_sha(initial)
    rng=np.random.default_rng(seed+10000)
    noise=[(x+.25*rng.normal(size=width)).astype(np.float32) for x in codes.reshape(-1,width)]
    arms={};common=None
    for name in ("none","fixed","decay","sham"):
        h=copy.deepcopy(initial)
        with gap_link_trial(h,policy=GapPolicy(name,tau=12,max_gap=32),schedule=schedule,source_sha256=source,anchor_sha256=start,disposable=True) as receipts:
            for learn,t,o,x in events:
                if learn:h.reset_ca3_sequence()
                h.step(torch.from_numpy(x),ach=.8,adenosine=0.,learn=learn)
        assert h.tick_n==len(events)
        writer=[r for r in receipts if r["learn"]]
        identity=dict(w_ca3=data_sha256(h.w_ca3),w_assoc=data_sha256(h.w_ca3_assoc),source_codes=[r["code_sha256"] for r in writer])
        if common is None:common=identity
        elif identity!=common:raise RuntimeError("CA3 auto/assoc source writers differ across gap arms")
        bank=torch.tensor([r["actual_writer_code"] for r in writer],dtype=torch.float32)
        keys=[(r["trajectory"],r["ordinal"]) for r in writer]
        def prediction(cue):
            out=h.ca3_predict_next(cue).flatten()
            scores=(bank==out).float().mean(-1)
            top=torch.argsort(scores,descending=True,stable=True)
            return dict(predicted_bits=out.int().tolist(),top1=int(top[0]),top1_score=float(scores[top[0]]),
                        margin=float(scores[top[0]]-scores[top[1]]),drive_norm=float((cue@h.w_ca3_seq.T).norm()))
        direct=[];real=[];clock=h.tick_n
        for i,k in enumerate(keys):
            target=keys.index((k[0],k[1]+1)) if (k[0],k[1]+1) in keys else None
            eligible=target is not None and writer[target]["tick"]-writer[i]["tick"]<=32
            record=dict(index=i,key=list(k),target=target,eligible=eligible)
            direct.append(dict(**record,**prediction(bank[i])))
            out=h.step(torch.from_numpy(noise[i]),ach=.8,adenosine=0.,learn=False)
            cue=(h._binarize(out.ca3)>0).float()
            real.append(dict(**record,actual_query_tick=h.tick_n,actual_ca3_sha256=data_sha256(out.ca3),
                             actual_cue=cue.int().tolist(),**prediction(cue)))
        if h.tick_n-clock!=len(keys):raise RuntimeError("Actual native physical query count")
        arms[name]=dict(receipts=receipts,direct=direct,actual_queries=real,source_identity=identity,
                        seq_after_sha256=data_sha256(h.w_ca3_seq),actual_training_ticks=len(events),
                        actual_read_ticks=len(keys),sequence_writes=sum(r["sequence_write"] for r in receipts))
        print(seed,name,arms[name]["sequence_writes"],
              sum(x["eligible"] and x["top1"]==x["target"] for x in direct),
              sum(x["eligible"] and x["top1"]==x["target"] for x in real),flush=True)
    return dict(seed=seed,width=width,source_sha256=source,initial_sha256=start,eta_ca3=cfg.eta_ca3,
        trajectories=8,steps=4,policy=dict(tau=12,max_gap=32),arms=arms)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[89,97,101]);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unused output and unique bounded seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_CA3_GAP_DIAGNOSTIC",fixtures=rows,G3_tested=False,release_permitted=False),
         f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()

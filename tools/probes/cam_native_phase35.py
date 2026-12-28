"""Actual native certified raw sensory anchor decision with exact full-scan control."""
from __future__ import annotations
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_write_trial,sensory_read_trial
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.cam_native_phase33 import anchor_identity,queries

SEEDS=(271,277,281)
WIDTHS=(32,128)
LOADS=(16,32,64)
NOISE=(0.,.25,.5)


def build(seed,width,load):
    h=Hippocampus(HippocampusCfg(n_ec=width,n_dg=128,n_ca3=128,ca3_steps=6),seed=seed)
    x=np.random.default_rng(seed+width*100).normal(size=(load+8,width)).astype(np.float32)
    with sensory_write_trial(h,namespace=f"cam35-{seed}-{width}-{load}",count=load,disposable=True) as writes:
        for q in x[:load]:
            h.step(torch.from_numpy(q),ach=.8,adenosine=0.,learn=True);h.reset_ca3_sequence()
    return h,x,writes


def read(h,q,policy):
    c=copy.deepcopy(h);before=anchor_identity(c);tick=c.tick_n
    start=time.perf_counter();out=[]
    with sensory_read_trial(c,policy,disposable=True) as r:
        scope_seconds=time.perf_counter()-start;start=time.perf_counter()
        for x in q:out.append(c.step(torch.from_numpy(x),ach=.8,adenosine=0.,learn=False))
        read_seconds=time.perf_counter()-start
    if anchor_identity(c)!=before or c.tick_n-tick!=len(q):raise RuntimeError("Certified sensory read changed actual learned owner")
    rows=[dict(**x,mismatch=float(o.mismatch),actual_output_sha256=data_sha256(o.ca3)) for x,o in zip(r,out,strict=True)]
    assert all(x["actual_output_sha256"]==x["output_sha256"] and x["dht"] is None for x in rows)
    return dict(rows=rows,scope_seconds=scope_seconds,read_seconds=read_seconds,physical_ticks=len(q))


def controls():
    h=Hippocampus(HippocampusCfg(n_ec=32,n_dg=64,n_ca3=64,ca3_steps=6),seed=313)
    x=torch.randn(8,32,generator=torch.Generator().manual_seed(7));x[1]=x[0]+1e-4
    with sensory_write_trial(h,namespace="cam35-near-tie",count=8,disposable=True) as rows:
        for v in x:h.step(v,ach=.8,adenosine=0.,learn=True);h.reset_ca3_sequence()
    q=x[:1].numpy().copy()
    a=read(h,q,SensoryPolicy("raw_scan_only",.75,.2))
    b=read(h,q,SensoryPolicy("certified_raw",.75,.2,projection_fraction=.75))
    assert a["rows"][0]["chosen_eid"] is None and b["rows"][0]["chosen_eid"] is None
    assert a["rows"][0]["actual_output_sha256"]==b["rows"][0]["actual_output_sha256"]
    return dict(source="near_tied_actual_sensory_writes",actual_writes=rows,exact=a,certified=b)


def run(seed):
    rows=[]
    for width in WIDTHS:
        for load in LOADS:
            h,ec,writes=build(seed,width,load);eids=[r["eid"] for r in writes]
            for noise in NOISE:
                q=queries(ec,seed,noise)
                arms={"full":read(h,q,SensoryPolicy("raw_scan_only",.75,.2))}
                for name,frac in (("half",.5),("three_quarters",.75)):
                    result=read(h,q,SensoryPolicy("certified_raw",.75,.2,projection_fraction=frac))
                    full=arms["full"]["rows"]
                    for a,b in zip(full,result["rows"],strict=True):
                        assert a["chosen_eid"]==b["chosen_eid"] and a["actual_output_sha256"]==b["actual_output_sha256"]
                        assert a["mismatch"]==b["mismatch"] and a["source"]==b["source"]
                        assert not b["certificate"]["bound_violation"]
                    arms[name]=result
                rows.append(dict(seed=seed,width=width,load=load,noise=noise,eids=eids,writes=writes,arms=arms))
            print(seed,width,load,[(n,sum(r["certificate"]["exact_evaluations"] for x in rows[-3:] for r in x["arms"][n]["rows"])) for n in ("half","three_quarters")],flush=True)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unused output, unique bounded seeds")
    rows=[r for seed in a.seeds for r in run(seed)]
    with a.out.open("x") as f:json.dump(dict(status="CERTIFIED_NATIVE_SENSORY_DECISION_DIAGNOSTIC_NOT_ACCEPTED",
         source_sha256=runtime_source_sha256(),frozen_threshold=.75,frozen_margin=.2,fixtures=rows,
         near_tie_control=controls(),G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()

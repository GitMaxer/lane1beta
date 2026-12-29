"""Actual native CA3 rank-one redundancy dosing on fresh mixed-view learning."""
from __future__ import annotations
import argparse,copy,gzip,hashlib,json,math
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_ca3_auto_writer import AutoPolicy,auto_owner_sha,auto_writer_trial
from ziwago.research.cam_ca3_dose import dose_writer_trial
from tools.probes.cam_observation_curriculum_probe import (
    OLD,NOVEL,DISTRACTORS,NOISE,GEOMETRIES,SCENARIOS,score,dump,counts,records)
from tools.probes.cam_observation_phase_geometry_probe import geodesic_directions

MODES=("adaptive","native","uniform","shuffled","delta_only","decay_only")
SEEDS=(2393,2399,2411,2417,2423)


def make_fixture(seed,width,n,scenario,source,*,modes=MODES):
    rng=np.random.default_rng(np.random.SeedSequence([seed,width,n,143,int(scenario=="cluster")]))
    count=OLD+n+DISTRACTORS+NOVEL
    if scenario=="iid":
        centers=rng.normal(size=(count,width)).astype(np.float32)
    else:
        base=rng.normal(size=(4,width))
        centers=(base[np.arange(count)%4]+.45*rng.normal(size=(count,width))).astype(np.float32)
    directions=rng.normal(size=(4,n,width)).astype(np.float32)
    rounds=tuple(tuple(map(int,rng.permutation(n))) for _ in range(4))
    cfg=HippocampusCfg(n_ec=width,n_dg=128,n_ca3=128,ca3_steps=6)
    initial=Hippocampus(cfg,seed=seed)
    A=initial.grid_freq.double().numpy()[:,None]*initial.w_in_ec.double().numpy()
    variants=[geodesic_directions(centers[OLD+i],A,directions[:,i],low=True,antithetic=False)
              for i in range(n)]
    # Fixed mixed curriculum: two exact clean repeats interleaved with
    # low-phase variants. The dose sees only the actual writer code.
    common=[(i,centers[i]) for i in range(OLD+n)]
    exposure=[(OLD+i,centers[OLD+i] if r in (0,2) else variants[i][r]) for r,order in enumerate(rounds) for i in order]
    distractor=[(i,centers[i]) for i in range(OLD+n,OLD+n+DISTRACTORS)]
    samples=common+exposure+distractor
    start=len(common);stop=start+len(exposure)
    schedule=tuple(data_sha256(torch.from_numpy(x)) for _,x in samples)
    q_rng=np.random.default_rng(np.random.SeedSequence([seed,width,n,14301,int(scenario=="cluster")]))
    panel=[]
    ids=list(range(OLD+n))+list(range(OLD+n+DISTRACTORS,count))
    for noise in NOISE:
        for repeat in range(2):
            for i in q_rng.permutation(ids):
                e=q_rng.normal(size=width);q=(centers[i].astype(np.float64)+noise*e*np.sqrt(width)/np.linalg.norm(e)).astype(np.float32)
                panel.append((int(i) if i<OLD+n else -1,noise,repeat,q))
    assert modes[0]=="adaptive"
    arms={};expected_codes=None;null=None
    for mode in modes:
        h=copy.deepcopy(initial);captured=[];post=None;baseline=None
        yoke=()
        yoke_source={"uniform":"adaptive","shuffled":"adaptive",
                     "field_uniform":"field_deficit","field_shuffled":"field_deficit",
                     "protected_uniform":"field_protected","protected_shuffled":"field_protected"}.get(mode)
        if yoke_source is not None:
            adaptive=[r["dose"] for r in arms[yoke_source]["dose_receipts"][start:stop]]
            split=max(0,min(len(adaptive),h.capacity-start))
            chunks=[adaptive[:split],adaptive[split:]]
            rng2=np.random.default_rng(np.random.SeedSequence([seed,width,n,14302,int(scenario=="cluster")]))
            if mode.endswith("uniform"):
                yoke=tuple(d for group in chunks if group for d in [math.fsum(group)/len(group)]*len(group))
            else:
                yoke=tuple(float(d) for group in chunks if group for d in rng2.permutation(group))
        with auto_writer_trial(h,policy=AutoPolicy("native"),schedule=schedule,source_sha256=source,
                               anchor_sha256=auto_owner_sha(h),disposable=True) as rs:
            scope=(nullcontext([]) if mode=="native" else dose_writer_trial(h,
                mode="yoked" if yoke_source is not None else mode,start=start,stop=stop,
                yoked=yoke,disposable=True))
            with scope as doses:
                for t,(family,x) in enumerate(samples,1):
                    h.reset_ca3_sequence()
                    h.step(torch.from_numpy(x),ach=.8,adenosine=0.,learn=True)
                    captured.append(dict(**rs[-1],family=family,concept=h.last_winner_concept_idx))
                    if t==start:
                        if mode=="adaptive":baseline=score(h,panel,captured[:start])
                        else:assert data_sha256(h.w_ca3)==arms["adaptive"]["receipts"][start-1]["after_auto_sha256"]
                    if t==stop:
                        post=score(h,panel,captured[:start])
        retained=score(h,panel,captured[:start])
        assert h.n_stored==h.tick_n==len(samples)
        codes=[r["code_sha256"] for r in captured]
        if expected_codes is None:expected_codes=codes
        else:assert expected_codes==codes
        arms[mode]=dict(post=post,retention=retained,receipts=captured,dose_receipts=doses,
                        n_stored=h.n_stored,final_tick=h.tick_n)
        if baseline is not None:null=baseline
        print(seed,width,scenario,mode,flush=True)
    return dict(seed=seed,width=width,n=n,scenario=scenario,capacity=initial.capacity,start=start,stop=stop,
                centers=centers.tolist(),rounds=rounds,
                samples=[dict(family=i,input=x.tolist()) for i,x in samples],anchors=arms["adaptive"]["receipts"][:start],
                baseline=null,panel=[dict(label=i,noise=noise,repeat=r,input=x.tolist()) for i,noise,r,x in panel],
                arms=arms)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-dev",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error("New output required")
    source=runtime_source_sha256()
    with gzip.open(a.prior_dev,"rt") as s:prior=json.load(s)
    ps=prior["policies"]
    print("LOCKED prior thresholds", {k:v["best"] for k,v in ps.items()},flush=True)
    held=[make_fixture(s,w,n,c,source) for s in SEEDS for w,n in GEOMETRIES for c in SCENARIOS]
    assert runtime_source_sha256()==source
    summary=[]
    for mode in MODES:
        for stage in ("post","retention"):
            for channel in ("raw","ca3","concept"):
                rs=list(records(held,mode,stage,channel))
                for group,select in (("old",lambda x:0<=x<8),("new",lambda x:x>=8),("novel",lambda x:x<0)):
                    rows=[r for r in rs if select(r[0])]
                    for noise in (None,*NOISE):
                        subset=[r for r in rows if noise is None or r[1]==noise]
                        policy=ps.get(channel,ps["ca3"])["best"]
                        summary.append(dict(mode=mode,stage=stage,channel=channel,group=group,noise=noise,n=len(subset),
                            unguarded=counts(subset,-100,0),guarded=counts(subset,policy["threshold"],policy["margin"])))
    result=dict(status="NATIVE_CA3_REDUNDANCY_DOSE_DIAGNOSTIC",source_sha256=source,held_seeds=SEEDS,
                prior_dev_sha256=hashlib.sha256(a.prior_dev.read_bytes()).hexdigest(),
                policies=ps,held=held,summary=summary,G3_tested=False,release_permitted=False)
    dump(a.out,result)
    for r in summary:
        if r["noise"] is None:print(r,flush=True)

if __name__=="__main__":main()

"""Actual native EC phase shrink via TRAIN-only residual covariance."""
from __future__ import annotations
import argparse,copy,gzip,hashlib,json
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_ca3_auto_writer import AutoPolicy,auto_owner_sha,auto_writer_trial
from ziwago.research.cam_ec_residual_shrink import MODES,fit_shrink
from tools.probes.cam_observation_curriculum_probe import OLD,NOVEL,DISTRACTORS,NOISE,GEOMETRIES,SCENARIOS,counts,records,dump,frozen_sha
from tools.probes.cam_dg_margin_probe import score

SEEDS=(2579,2591,2593,2609,2617)


def write(h,samples,source):
    schedule=tuple(data_sha256(torch.from_numpy(x)) for _,x in samples)
    rows=[];h.reset_ca3_sequence()
    with auto_writer_trial(h,policy=AutoPolicy("native"),schedule=schedule,source_sha256=source,
                           anchor_sha256=auto_owner_sha(h),disposable=True) as rs:
        for i,x in samples:
            h.reset_ca3_sequence();out=h.step(torch.from_numpy(x),ach=.8,adenosine=0.,learn=True)
            scale=.6+.4*(.5*(1.+h.theta_osc())*(.5+.5*.8))
            assert torch.equal(out.ec*scale,out.ec_gated)
            rows.append(dict(**rs[-1],family=i,concept=h.last_winner_concept_idx,
                ec=out.ec.flatten().tolist(),ec_sha256=data_sha256(out.ec.flatten()),scale=scale,
                dg=out.dg.flatten().nonzero().flatten().tolist(),dg_sha256=data_sha256(out.dg),
                W_ec_sha256=data_sha256(h.w_in_ec)))
    h.reset_ca3_sequence()
    return rows


def fixture(seed,width,n,scenario,source):
    rng=np.random.default_rng(np.random.SeedSequence([seed,width,n,147,int(scenario=="cluster")]))
    count=OLD+n+DISTRACTORS+NOVEL
    if scenario=="iid":centers=rng.normal(size=(count,width)).astype(np.float32)
    else:
        base=rng.normal(size=(4,width));centers=(base[np.arange(count)%4]+.45*rng.normal(size=(count,width))).astype(np.float32)
    directions=rng.normal(size=(4,n,width)).astype(np.float32)
    rounds=tuple(tuple(map(int,rng.permutation(n))) for _ in range(4))
    cfg=HippocampusCfg(n_ec=width,n_dg=128,n_ca3=128,ca3_steps=6)
    initial=Hippocampus(cfg,seed=seed)
    common=[(i,centers[i]) for i in range(OLD+n)]
    exposure=[]
    # Fit solely on actual independent raw training variations, not held
    # directions and not oracle-designed low-phase perturbation.
    for r,order in enumerate(rounds):
        for i in order:
            c=centers[OLD+i];d=directions[r,i].astype(np.float64)
            x=(c.astype(np.float64)+(.1 if r<2 else .2)*np.sqrt(width)*d/np.linalg.norm(d)).astype(np.float32)
            exposure.append((OLD+i,x))
    distractors=[(i,centers[i]) for i in range(OLD+n,OLD+n+DISTRACTORS)]
    start=len(common);stop=start+len(exposure)
    prefix=copy.deepcopy(initial);anchors=write(prefix,common,source);pin=frozen_sha(prefix)
    acquisition=copy.deepcopy(prefix);manifest=write(acquisition,exposure,source)
    # Explicit actual TRAIN acquisition and source hashes; physical cost
    # shared by all arms. No held evidence is accessed during fitting.
    assert all(r["input_sha256"]==data_sha256(torch.from_numpy(x)) and r["family"]==i
               for r,(i,x) in zip(manifest,exposure,strict=True))
    assert all(r["input_sha256"]==data_sha256(torch.from_numpy(x)) for r,(_,x) in zip(anchors,common,strict=True))
    X=torch.from_numpy(centers[:start]);Z=torch.from_numpy(np.stack([x for _,x in exposure]))
    owners=tuple(i for i,_ in exposure)
    q_rng=np.random.default_rng(np.random.SeedSequence([seed,width,n,14701,int(scenario=="cluster")]))
    panel=[];ids=list(range(OLD+n))+list(range(OLD+n+DISTRACTORS,count))
    for noise in NOISE:
        for rep in range(2):
            for i in q_rng.permutation(ids):
                e=q_rng.normal(size=width);q=(centers[i].astype(np.float64)+noise*e*np.sqrt(width)/np.linalg.norm(e)).astype(np.float32)
                panel.append((int(i) if i<OLD+n else -1,noise,rep,q))
    baseline=score(prefix,panel,anchors)
    arms={}
    for mode in MODES:
        h=copy.deepcopy(prefix);assert frozen_sha(h)==pin
        candidate,receipt=fit_shrink(h.w_in_ec,X,Z,owners,mode=mode,seed=seed+147)
        h.w_in_ec.copy_(candidate)
        checks=[];max_ec=0.
        for r,v in zip(anchors,X,strict=True):
            ec=h.encode_ec(v[None,:],ach=.8)
            orig=torch.tensor(r["ec"],dtype=torch.float32)
            drift=float((ec.flatten()-orig).abs().max());max_ec=max(max_ec,drift)
            dg=h.dg_code(ec*r["scale"],track_usage=False)
            win=dg.flatten().nonzero().flatten().tolist()
            checks.append(dict(ec_drift=drift,dg_unchanged=win==r["dg"]))
        accepted=max_ec<=1e-4 and all(r["dg_unchanged"] for r in checks)
        if not accepted:h.w_in_ec.copy_(initial.w_in_ec)
        receipt.update(accepted=accepted,prefix_checks=checks,actual_W_sha256=data_sha256(h.w_in_ec))
        post_ex=write(h,exposure,source);post=score(h,panel,anchors)
        distract=write(h,distractors,source);retention=score(h,panel,anchors)
        arms[mode]=dict(post=post,retention=retention,exposures=post_ex,distractors=distract,
                        fit=receipt,n_stored=h.n_stored,final_tick=h.tick_n)
        # Causal read-only cut restores only original EC matrix while
        # retaining the downstream learned native CA3 state.
        if mode in ("learned","full"):
            off=copy.deepcopy(h);off.w_in_ec.copy_(initial.w_in_ec)
            arms[mode]["ablation"]=score(off,panel,anchors)
        print(seed,width,scenario,mode,accepted,flush=True)
    return dict(seed=seed,width=width,n=n,scenario=scenario,capacity=initial.capacity,start=start,stop=stop,
                centers=centers.tolist(),rounds=rounds,initial_W=initial.w_in_ec.tolist(),grid_freq=initial.grid_freq.tolist(),
                grid_phase=initial.grid_phase.tolist(),anchors=anchors,acquisition=manifest,
                exposure_inputs=[dict(family=i,input=x.tolist()) for i,x in exposure],
                distractor_inputs=[dict(family=i,input=x.tolist()) for i,x in distractors],
                baseline=baseline,panel=[dict(label=i,noise=noise,repeat=r,input=x.tolist()) for i,noise,r,x in panel],arms=arms)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-dev",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error("New output required")
    source=runtime_source_sha256()
    with gzip.open(a.prior_dev,"rt") as s:prior=json.load(s)
    ps=prior["policies"];ps["dg"]={"best":{"threshold":2,"margin":1}};ps["ec"]={"best":{"threshold":.9,"margin":.1}}
    print("LOCKED prior thresholds",{k:v["best"] for k,v in ps.items()},flush=True)
    held=[fixture(s,w,n,c,source) for s in SEEDS for w,n in GEOMETRIES for c in SCENARIOS]
    assert runtime_source_sha256()==source
    summary=[]
    for mode in MODES:
        for stage in ("post","retention","ablation") if mode in ("learned","full") else ("post","retention"):
            for channel in ("ec","dg","raw","ca3","concept"):
                rs=list(records(held,mode,stage,channel))
                for group,select in (("old",lambda x:0<=x<8),("new",lambda x:x>=8),("novel",lambda x:x<0)):
                    rows=[r for r in rs if select(r[0])]
                    for noise in (None,*NOISE):
                        subset=[r for r in rows if noise is None or r[1]==noise]
                        policy=ps.get(channel,ps["ca3"])["best"]
                        summary.append(dict(mode=mode,stage=stage,channel=channel,group=group,noise=noise,n=len(subset),
                            unguarded=counts(subset,-100,0),guarded=counts(subset,policy["threshold"],policy["margin"])))
    result=dict(status="NATIVE_EC_RESIDUAL_PHASE_SHRINK_DIAGNOSTIC",source_sha256=source,held_seeds=SEEDS,
                prior_dev_sha256=hashlib.sha256(a.prior_dev.read_bytes()).hexdigest(),
                policies=ps,held=held,summary=summary,G3_tested=False,release_permitted=False)
    dump(a.out,result)
    for r in summary:
        if r["noise"] is None:print(r,flush=True)
if __name__=="__main__":main()

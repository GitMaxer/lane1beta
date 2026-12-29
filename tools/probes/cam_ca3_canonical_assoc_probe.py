"""Fresh native physical TRAIN canonical association with held near-cue reads."""
from __future__ import annotations
import argparse,copy,gzip,hashlib,json
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_ca3_auto_writer import AutoPolicy,auto_owner_sha,auto_writer_trial
from ziwago.research.cam_ca3_canonical_assoc import MODES,observed_cue,build_plan,canonical_trial,association_delta
from tools.probes.cam_observation_curriculum_probe import OLD,NOVEL,DISTRACTORS,NOISE,GEOMETRIES,SCENARIOS,score,dump,counts,records
from tools.probes.cam_observation_phase_geometry_probe import geodesic_directions

SEEDS=(2459,2467,2473,2477,2503)


def fixture(seed,width,n,scenario,source,*,modes=MODES):
    rng=np.random.default_rng(np.random.SeedSequence([seed,width,n,145,int(scenario=="cluster")]))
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
    common=[(i,centers[i]) for i in range(OLD+n)]
    # Exactly four physical TRAIN views: one repeat plus three distinct
    # low-phase directions. No held inputs are included in the manifest.
    exposure=[(OLD+i,centers[OLD+i] if r==0 else variants[i][r]) for r,order in enumerate(rounds) for i in order]
    distractor=[(i,centers[i]) for i in range(OLD+n,OLD+n+DISTRACTORS)]
    samples=common+exposure+distractor
    start=len(common);stop=start+len(exposure)
    xs=[torch.from_numpy(x) for _,x in samples]
    schedule=tuple(data_sha256(x) for x in xs)
    # Independent shared physical TRAIN-only acquisition (cost separately
    # counted); all arms consume identical manifest and learning budget.
    h=copy.deepcopy(initial);observed=[];witness=[]
    with auto_writer_trial(h,policy=AutoPolicy("native"),schedule=schedule,source_sha256=source,
                           anchor_sha256=auto_owner_sha(h),disposable=True) as receipts:
        for i,x in zip((i for i,_ in samples),xs,strict=True):
            h.reset_ca3_sequence();h.step(x,ach=.8,adenosine=0.,learn=True)
            observed.append(observed_cue(h,x))
            witness.append(dict(**receipts[-1],family=i,concept=h.last_winner_concept_idx))
    assert h.n_stored==h.tick_n==len(samples)
    plan=build_plan(tuple(observed),tuple(i for i,_ in samples),start,stop)
    pin=data_sha256(plan)
    q_rng=np.random.default_rng(np.random.SeedSequence([seed,width,n,14501,int(scenario=="cluster")]))
    panel=[]
    ids=list(range(OLD+n))+list(range(OLD+n+DISTRACTORS,count))
    for noise in NOISE:
        for repeat in range(2):
            for i in q_rng.permutation(ids):
                e=q_rng.normal(size=width);q=(centers[i].astype(np.float64)+noise*e*np.sqrt(width)/np.linalg.norm(e)).astype(np.float32)
                panel.append((int(i) if i<OLD+n else -1,noise,repeat,q))
    arms={};baseline=None
    for mode in modes:
        candidate=copy.deepcopy(initial);native=[]
        with auto_writer_trial(candidate,policy=AutoPolicy("native"),schedule=schedule,source_sha256=source,
                              anchor_sha256=auto_owner_sha(candidate),disposable=True) as rs:
            with canonical_trial(candidate,plan=plan,expected_sha256=pin,mode="native" if mode in ("self_centered","wrong_centered") else mode,disposable=True) as (observe,assoc):
                for t,(family,x) in enumerate(zip((i for i,_ in samples),xs,strict=True),1):
                    candidate.reset_ca3_sequence();candidate.step(x,ach=.8,adenosine=0.,learn=True)
                    native.append(dict(**rs[-1],family=family,concept=candidate.last_winner_concept_idx))
                    assert rs[-1]["after_auto_sha256"]==witness[t-1]["after_auto_sha256"]
                    assert rs[-1]["code_sha256"]==witness[t-1]["code_sha256"]
                    observe(x)
                    if mode in ("self_centered","wrong_centered"):
                        # Detached matched negative-control intervention only.
                        # Native manifest validation has just completed; use the
                        # exact same actual source and gated TRAIN target set.
                        row=assoc[-1];row["mode"]=mode
                        if row["reason"]=="paired":
                            r=plan["rows"][t-1]
                            raw=torch.tensor(r["raw"],dtype=torch.float32)
                            code=torch.tensor(r["writer_code"],dtype=torch.float32)
                            target=code if mode=="self_centered" else torch.tensor(plan["rows"][row["wrong_index"]]["writer_code"],dtype=torch.float32)
                            delta=association_delta(raw,code,target,"centered")
                            W=candidate.w_ca3_assoc
                            assert data_sha256(W)==row["pre_assoc_sha256"]
                            W.copy_((W+delta).clamp(-1.,1.))
                            row.update(delta_sha256=data_sha256(delta),target_code_sha256=data_sha256(target),
                                       delta_norm=float(delta.norm()),post_assoc_sha256=data_sha256(W))
                    if t==start and mode=="native":baseline=score(candidate,panel,witness[:start])
                    if t==stop:post=score(candidate,panel,witness[:start])
        retained=score(candidate,panel,witness[:start])
        result=dict(post=post,retention=retained,receipts=native,association_receipts=assoc,
                    n_stored=candidate.n_stored,final_tick=candidate.tick_n)
        # Native readout with only the learned association matrix removed,
        # on a disposable retention clone. No held labels steer the cut.
        if mode in ("bipolar","continuous","centered"):
            off=copy.deepcopy(candidate);off.w_ca3_assoc.zero_()
            result["ablation"]=score(off,panel,witness[:start])
        arms[mode]=result
        print(seed,width,scenario,mode,flush=True)
    return dict(seed=seed,width=width,n=n,scenario=scenario,capacity=initial.capacity,start=start,stop=stop,
                centers=centers.tolist(),rounds=rounds,train_inputs=[x.tolist() for x in xs],
                manifest=plan,manifest_sha256=pin,manifest_native=witness,anchors=witness[:start],baseline=baseline,
                panel=[dict(label=i,noise=noise,repeat=r,input=x.tolist()) for i,noise,r,x in panel],arms=arms)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-dev",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error("New output required")
    source=runtime_source_sha256()
    with gzip.open(a.prior_dev,"rt") as s:prior=json.load(s)
    ps=prior["policies"]
    print("LOCKED prior thresholds",{k:v["best"] for k,v in ps.items()},flush=True)
    held=[fixture(s,w,n,c,source) for s in SEEDS for w,n in GEOMETRIES for c in SCENARIOS]
    assert runtime_source_sha256()==source
    summary=[]
    for mode in MODES:
        for stage in ("post","retention","ablation") if mode in ("bipolar","continuous","centered") else ("post","retention"):
            for channel in ("raw","ca3","concept"):
                rs=list(records(held,mode,stage,channel))
                for group,select in (("old",lambda x:0<=x<8),("new",lambda x:x>=8),("novel",lambda x:x<0)):
                    rows=[r for r in rs if select(r[0])]
                    for noise in (None,*NOISE):
                        subset=[r for r in rows if noise is None or r[1]==noise]
                        policy=ps.get(channel,ps["ca3"])["best"]
                        summary.append(dict(mode=mode,stage=stage,channel=channel,group=group,noise=noise,n=len(subset),
                            unguarded=counts(subset,-100,0),guarded=counts(subset,policy["threshold"],policy["margin"])))
    result=dict(status="NATIVE_CA3_CANONICAL_TRAIN_ASSOCIATION_DIAGNOSTIC",source_sha256=source,held_seeds=SEEDS,
                prior_dev_sha256=hashlib.sha256(a.prior_dev.read_bytes()).hexdigest(),
                policies=ps,held=held,summary=summary,G3_tested=False,release_permitted=False)
    dump(a.out,result)
    for r in summary:
        if r["noise"] is None:print(r,flush=True)
if __name__=="__main__":main()

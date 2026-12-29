"""Fresh mixed-density native sensory radial/geometry calibration and reserve."""
import argparse,gzip,json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_write_trial
from ziwago.organism.trainer_handoff import runtime_source_sha256
from tools.probes.cam_native_phase35 import read
from tools.probes.cam_sensory_modal_fusion_probe import GEOMETRIES,panel,summary,THRESHOLDS
from tools.probes.cam_sensory_geometry_probe import MARGINS,RELATIVE,BISECTOR

DEV=(2039,2053,2063)
RESERVE=(2069,2081,2083)
SCENARIOS=("iid","cluster","mixed")
DEV_NOISE=(0.,.35,.7,1.,1.3)
HELD_NOISE=DEV_NOISE+(1.6,)
RADII=(.1,.2,.25,.35,.5,.65,.8,1.,1.25,1.5)
RADIAL_KINDS=("nearest","third","query_second")

def build(seed,width,load,scenario):
    h=Hippocampus(HippocampusCfg(n_ec=width,n_dg=128,n_ca3=128,ca3_steps=6),seed=seed)
    rng=np.random.default_rng(seed+width*100+100000*SCENARIOS.index(scenario))
    n=load+load//4
    if scenario=="iid":x=rng.normal(size=(n,width)).astype(np.float32)
    else:
        centers=rng.normal(size=(4,width));idx=np.arange(n)%4
        scale=np.full(n,.45) if scenario=="cluster" else np.asarray([.20,.45,.75,1.])[idx]
        x=(centers[idx]+scale[:,None]*rng.normal(size=(n,width))).astype(np.float32)
    with sensory_write_trial(h,namespace=f"cam135-{seed}-{width}-{load}-{scenario}",count=load,disposable=True) as writes:
        for q in x[:load]:
            h.step(torch.from_numpy(q),ach=.8,adenosine=0.,learn=True);h.reset_ca3_sequence()
    assert h.tick_n==h.n_stored==len(h.episodes)==len(writes)==load
    bank=[dict(eid=r["eid"],input=h.cam_sensory_anchors[r["eid"]]["input"].tolist(),ca3=e[2].flatten().tolist(),
               writer_bits=(h._binarize(e[2])>0).int().flatten().tolist()) for r,e in zip(writes,h.episodes,strict=True)]
    return h,x,writes,bank

def acquire(seeds,noises,policies=None):
    rows=[]
    for seed in seeds:
        for width,load in GEOMETRIES:
            for scenario in SCENARIOS:
                h,x,writes,bank=build(seed,width,load,scenario)
                panels=[]
                for noise in noises:
                    q,labels,order=panel(x,writes,seed,width,scenario,noise)
                    if policies is None:arms={"observe":read(h,q,SensoryPolicy("radial_observe",.75,.2,fallback="native"))}
                    else:arms={name:read(h,q,p) for name,p in policies.items()}
                    panels.append(dict(noise=noise,labels=labels,order=order,arms=arms))
                rows.append(dict(seed=seed,width=width,load=load,scenario=scenario,writes=writes,bank=bank,panels=panels))
                print("DEV" if policies is None else "HELD",seed,width,scenario,flush=True)
    return rows

def grids():
    # Identical raw and geometry floor grids to CXXXIV, expanded radius
    # only in the candidate families that evaluate it.
    yield "raw",(None,),(0.,),(None,),(0.,)
    yield "relative",("relative",),RELATIVE,(None,),(0.,)
    yield "bisector",("bisector",),BISECTOR,(None,),(0.,)
    yield "radial",("relative",),(0.,),RADIAL_KINDS,RADII
    # Equal-sized subgrids for both angular confidence families.
    yield "joint",("relative","bisector"),None,RADIAL_KINDS,RADII

def calibrate(rows):
    obs=[(label,r) for f in rows for p in f["panels"] for label,r in zip(p["labels"],p["arms"]["observe"]["rows"],strict=True)]
    y=np.asarray([-1 if label is None else label for label,_ in obs]);ranks=[r["ranks"]["radial_observe"] for _,r in obs]
    eid=np.array([r[0][0] for r in ranks]);s=np.array([r[0][1] for r in ranks]);g=np.array([r[0][1]-r[1][1] for r in ranks])
    geom={k:np.array([r["geometry"][k] if r["geometry"]["valid"] else -1. for _,r in obs]) for k in ("relative","bisector")}
    rad={k:np.array([r["radial"][k] if r["radial"]["valid"] else np.inf for _,r in obs]) for k in RADIAL_KINDS}
    correct=y==eid;wrong=(y>=0)&~correct;unknown=y<0
    groups={}
    for mode,gkinds,glevels,rkinds,rlevels in grids():
        trials=[]
        for th in THRESHOLDS:
            for margin in MARGINS:
                if mode!="raw" and margin<.005:continue
                base=(s>=th)&(g>0)&(g>=margin)
                for gk in gkinds:
                    gl=glevels if glevels is not None else (RELATIVE if gk=="relative" else BISECTOR)
                    for gt in gl:
                        ag=base if gk is None else base&(geom[gk]>=gt)
                        for rk in rkinds:
                            for rt in rlevels:
                                a=ag if rk is None else ag&(rad[rk]<=rt)
                                c=int((a&correct).sum());w=int((a&wrong).sum());u=int((a&unknown).sum())
                                trials.append(dict(kind=mode,threshold=th,margin=margin,geometry_kind=gk,geometry_threshold=gt,
                                    radial_kind=rk,radial_limit=rt,correct=c,wrong=w,unknown=u,
                                    known_abstention=int((y>=0).sum())-c-w,unknown_abstention=int(unknown.sum())-u))
        safe=[r for r in trials if r["wrong"]==r["unknown"]==0]
        if not safe:raise RuntimeError("No safe development policy")
        best=max(safe,key=lambda r:(r["correct"],r["threshold"],r["margin"],r["geometry_threshold"],-r["radial_limit"]))
        groups[mode]=dict(best=best,trials=trials)
    return groups

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);p.add_argument("--dev-checkpoint",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or a.dev_checkpoint.exists():p.error("Require new output")
    source=runtime_source_sha256()
    dev=acquire(DEV,DEV_NOISE);groups=calibrate(dev)
    print("LOCKED",[(k,v["best"]) for k,v in groups.items()],flush=True)
    with gzip.open(a.dev_checkpoint,"xt") as f:json.dump(dict(source_sha256=source,development=dev,calibration=groups),f,separators=(",",":"),allow_nan=False)
    raw=groups["raw"]["best"]
    policies={"raw_fixed":SensoryPolicy("raw_scan_only",.75,.2),"raw_cal":SensoryPolicy("raw_scan_only",raw["threshold"],raw["margin"])}
    for k in ("relative","bisector","radial","joint"):
        b=groups[k]["best"];mode="radial_admit" if b["radial_kind"] is not None else "geometry_admit"
        policies[k]=SensoryPolicy(mode,b["threshold"],b["margin"],geometry_kind=b["geometry_kind"],geometry_threshold=b["geometry_threshold"],
                    radial_kind=b["radial_kind"] or "nearest",radial_limit=b["radial_limit"] if b["radial_kind"] else .5)
    held=acquire(RESERVE,HELD_NOISE,policies)
    assert runtime_source_sha256()==source
    result=dict(status="ACTUAL_NATIVE_SENSORY_RADIAL",source_sha256=source,development_seeds=DEV,reserve_seeds=RESERVE,
        development=dev,calibration=groups,policies={k:asdict(v) for k,v in policies.items()},held=held,summary=summary(held),
        G3_tested=False,release_permitted=False)
    with gzip.open(a.out,"xt") as f:json.dump(result,f,separators=(",",":"),allow_nan=False)
    print("HELD summary",result["summary"],flush=True)
if __name__=="__main__":main()

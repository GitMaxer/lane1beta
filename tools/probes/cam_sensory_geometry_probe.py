"""Fresh DEV/RESERVE native sensory source geometry, no held retuning."""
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
from tools.probes.cam_sensory_modal_fusion_probe import GEOMETRIES,SCENARIOS,panel,summary,THRESHOLDS

DEV=(1987,1993)
RESERVE=(1997,1999,2003)
DEV_NOISE=(0.,.35,.7,1.)
HELD_NOISE=DEV_NOISE+(1.3,)
MARGINS=(0.,.005,.01,.025,.05,.1,.15,.2,.3)
RELATIVE=(.1,.2,.3,.4,.5,.65,.8,1.)
BISECTOR=(.03,.05,.08,.1,.15,.2,.3,.4)

def build(seed,width,load,scenario):
    h=Hippocampus(HippocampusCfg(n_ec=width,n_dg=128,n_ca3=128,ca3_steps=6),seed=seed)
    rng=np.random.default_rng(seed+width*100+(100000 if scenario=="cluster" else 0))
    n=load+load//4
    if scenario=="iid":x=rng.normal(size=(n,width)).astype(np.float32)
    else:
        centers=rng.normal(size=(4,width))
        x=(centers[np.arange(n)%4]+.45*rng.normal(size=(n,width))).astype(np.float32)
    if scenario=="near_duplicate":x[1]=x[0]+1e-4
    with sensory_write_trial(h,namespace=f"cam134-{seed}-{width}-{load}-{scenario}",count=load,disposable=True) as writes:
        for q in x[:load]:
            h.step(torch.from_numpy(q),ach=.8,adenosine=0.,learn=True);h.reset_ca3_sequence()
    assert h.tick_n==h.n_stored==len(h.episodes)==len(writes)==load
    bank=[]
    for r,e in zip(writes,h.episodes,strict=True):
        bank.append(dict(eid=r["eid"],input=h.cam_sensory_anchors[r["eid"]]["input"].tolist(),
                         ca3=e[2].flatten().tolist(),writer_bits=(h._binarize(e[2])>0).int().flatten().tolist()))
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
                    if policies is None:
                        arms={"observe":read(h,q,SensoryPolicy("geometry_observe",.75,.2,fallback="native"))}
                    else:arms={name:read(h,q,p) for name,p in policies.items()}
                    panels.append(dict(noise=noise,labels=labels,order=order,arms=arms))
                rows.append(dict(seed=seed,width=width,load=load,scenario=scenario,writes=writes,bank=bank,panels=panels))
                print("DEV" if policies is None else "HELD",seed,width,scenario,flush=True)
    return rows

def calibrate(rows):
    obs=[(label,r) for f in rows for p in f["panels"] for label,r in zip(p["labels"],p["arms"]["observe"]["rows"],strict=True)]
    y=np.asarray([-1 if label is None else label for label,_ in obs])
    ranks=[r["ranks"]["geometry_observe"] for _,r in obs]
    eid=np.asarray([r[0][0] for r in ranks]);score=np.asarray([r[0][1] for r in ranks]);gap=np.asarray([r[0][1]-r[1][1] for r in ranks])
    g={k:np.asarray([r["geometry"][k] if r["geometry"]["valid"] else -1. for _,r in obs]) for k in ("relative","bisector")}
    groups={}
    for mode,thresholds in (("raw",(0.,)),("relative",RELATIVE),("bisector",BISECTOR)):
        trials=[]
        for th in THRESHOLDS:
            for margin in MARGINS:
                if mode!="raw" and margin<.005:continue
                for gt in thresholds:
                    take=(score>=th)&(gap>0)&(gap>=margin)
                    if mode!="raw":take&=g[mode]>=gt
                    trials.append(dict(kind=mode,threshold=th,margin=margin,geometry_threshold=gt,
                        correct=int(np.count_nonzero(take&(y==eid))),wrong=int(np.count_nonzero(take&(y>=0)&(y!=eid))),
                        unknown=int(np.count_nonzero(take&(y<0))),known_abstention=int(np.count_nonzero(~take&(y>=0))),
                        unknown_abstention=int(np.count_nonzero(~take&(y<0)))))
        safe=[r for r in trials if r["wrong"]==r["unknown"]==0]
        if not safe:raise RuntimeError("No safe development policy")
        groups[mode]=dict(best=max(safe,key=lambda r:(r["correct"],r["threshold"],r["margin"],r["geometry_threshold"])),trials=trials)
    return groups

def controls():
    h,x,w,b=build(2011,32,8,"near_duplicate")
    q=x[:2]
    arms={k:read(h,q,SensoryPolicy("geometry_admit",.0,.005,geometry_kind=k,geometry_threshold=0.)) for k in ("relative","bisector")}
    assert all(r["chosen_eid"] is None and r["geometry"]["reason"]=="near_duplicate_anchor" for a in arms.values() for r in a["rows"])
    return dict(seed=2011,width=32,load=8,writes=w,bank=b,arms=arms)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);p.add_argument("--dev-checkpoint",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or a.dev_checkpoint.exists():p.error("Require new output")
    source=runtime_source_sha256()
    dev=acquire(DEV,DEV_NOISE);groups=calibrate(dev)
    print("LOCKED",[(k,v["best"]) for k,v in groups.items()],flush=True)
    with gzip.open(a.dev_checkpoint,"xt") as f:json.dump(dict(source_sha256=source,development=dev,calibration=groups),f,separators=(",",":"),allow_nan=False)
    raw=groups["raw"]["best"]
    policies={"raw_fixed":SensoryPolicy("raw_scan_only",.75,.2),"raw_cal":SensoryPolicy("raw_scan_only",raw["threshold"],raw["margin"])}
    for k in ("relative","bisector"):
        b=groups[k]["best"];policies[k]=SensoryPolicy("geometry_admit",b["threshold"],b["margin"],geometry_kind=k,geometry_threshold=b["geometry_threshold"])
    held=acquire(RESERVE,HELD_NOISE,policies);near=controls()
    assert runtime_source_sha256()==source
    result=dict(status="ACTUAL_NATIVE_SENSORY_GEOMETRY",source_sha256=source,development_seeds=DEV,reserve_seeds=RESERVE,
        development=dev,calibration=groups,policies={k:asdict(v) for k,v in policies.items()},held=held,summary=summary(held),
        near_duplicate=near,G3_tested=False,release_permitted=False)
    with gzip.open(a.out,"xt") as f:json.dump(result,f,separators=(",",":"),allow_nan=False)
    print("HELD summary",result["summary"],flush=True)
if __name__=="__main__":main()

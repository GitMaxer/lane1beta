"""Actual native sensory DR calibration with clustered and unfamiliar inputs."""
import argparse,gzip,json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_write_trial
from ziwago.research.cam_sensory_modal_fusion import RAW_ONLY,FUSION_WEIGHTS,rank_modal
from ziwago.organism.trainer_handoff import runtime_source_sha256
from tools.probes.cam_native_phase35 import read

DEV=(1913,1931)
RESERVE=(1949,1951,1973)
GEOMETRIES=((32,32),(128,64))
SCENARIOS=("iid","cluster")
DEV_NOISE=(0.,.35,.7)
HELD_NOISE=DEV_NOISE+(1.,)
THRESHOLDS=(.5,.6,.7,.75,.8,.85,.9,.95,1.)
MARGINS=(0.,.02,.05,.1,.15,.2,.3)

def build(seed,width,load,scenario):
    h=Hippocampus(HippocampusCfg(n_ec=width,n_dg=128,n_ca3=128,ca3_steps=6),seed=seed)
    rng=np.random.default_rng(seed+width*100+(100000 if scenario=="cluster" else 0))
    n=load+load//4
    if scenario=="iid":x=rng.normal(size=(n,width)).astype(np.float32)
    else:
        centers=rng.normal(size=(4,width))
        x=(centers[np.arange(n)%4]+.45*rng.normal(size=(n,width))).astype(np.float32)
    with sensory_write_trial(h,namespace=f"cam133-{seed}-{width}-{load}-{scenario}",count=load,disposable=True) as writes:
        for q in x[:load]:
            h.step(torch.from_numpy(q),ach=.8,adenosine=0.,learn=True);h.reset_ca3_sequence()
    assert h.tick_n==h.n_stored==len(h.episodes)==len(writes)==load
    bank=[]
    for r,e in zip(writes,h.episodes,strict=True):
        bank.append(dict(eid=r["eid"],input=h.cam_sensory_anchors[r["eid"]]["input"].tolist(),
            ec=e[0].flatten().tolist(),dg=e[1].flatten().tolist(),ca3=e[2].flatten().tolist(),
            writer_bits=(h._binarize(e[2])>0).int().flatten().tolist()))
    return h,x,writes,bank

def panel(x,writes,seed,width,scenario,noise):
    rng=np.random.default_rng(seed+width*200+int(noise*1000)+(200000 if scenario=="cluster" else 0))
    q=x+noise*rng.normal(size=x.shape).astype(np.float32)
    order=rng.permutation(len(q));labels=[writes[i]["eid"] if i<len(writes) else None for i in order]
    return q[order],labels,order.tolist()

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
                        arms={"observe":read(h,q,SensoryPolicy("modal_observe",.75,.2,fallback="native"))}
                    else:
                        arms={name:read(h,q,p) for name,p in policies.items()}
                    panels.append(dict(noise=noise,labels=labels,order=order,arms=arms))
                rows.append(dict(seed=seed,width=width,load=load,scenario=scenario,writes=writes,bank=bank,panels=panels))
                print("DEV" if policies is None else "HELD",seed,width,scenario,flush=True)
    return rows

def calibrate(rows,weights_list):
    obs=[(label,r["modalities"]) for f in rows for p in f["panels"] for label,r in zip(p["labels"],p["arms"]["observe"]["rows"],strict=True)]
    trials=[]
    for weights in weights_list:
        packed=[]
        for label,modal in obs:
            ranked=rank_modal(modal,weights);eid,score=ranked[0];gap=score-ranked[1][1]
            packed.append((label,eid,score,gap))
        label=np.asarray([-1 if x[0] is None else x[0] for x in packed]);eid=np.asarray([x[1] for x in packed])
        score=np.asarray([x[2] for x in packed]);gap=np.asarray([x[3] for x in packed])
        for th in THRESHOLDS:
            for margin in MARGINS:
                take=(score>=th)&(gap>0)&(gap>=margin)
                trials.append(dict(weights=weights,threshold=th,margin=margin,correct=int(np.count_nonzero(take&(label==eid))),
                    wrong=int(np.count_nonzero(take&(label>=0)&(label!=eid))),unknown=int(np.count_nonzero(take&(label<0))),
                    known_abstention=int(np.count_nonzero(~take&(label>=0))),unknown_abstention=int(np.count_nonzero(~take&(label<0)))))
    feasible=[r for r in trials if r["wrong"]==r["unknown"]==0]
    if not feasible:raise RuntimeError("No safe development policy")
    best=max(feasible,key=lambda r:(r["correct"],r["threshold"],r["margin"],r["weights"][0]))
    return best,trials

def summary(rows):
    by={}
    for f in rows:
        for panel in f["panels"]:
            for name,a in panel["arms"].items():
                k=(name,f["scenario"],panel["noise"]);s=by.setdefault(k,dict(known=0,unknown=0,correct=0,wrong=0,known_abstention=0,unknown_admitted=0,unknown_abstention=0))
                for label,r in zip(panel["labels"],a["rows"],strict=True):
                    eid=r["chosen_eid"]
                    if label is None:
                        s["unknown"]+=1;s["unknown_admitted" if eid is not None else "unknown_abstention"]+=1
                    else:
                        s["known"]+=1;s["correct" if eid==label else "known_abstention" if eid is None else "wrong"]+=1
    return [dict(mode=k[0],scenario=k[1],noise=k[2],**v) for k,v in sorted(by.items())]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);p.add_argument("--dev-checkpoint",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or a.dev_checkpoint.exists():p.error("Require new output")
    source=runtime_source_sha256()
    dev=acquire(DEV,DEV_NOISE)
    raw,rt=calibrate(dev,(RAW_ONLY,));fusion,ft=calibrate(dev,FUSION_WEIGHTS)
    print("LOCKED raw",raw,"fusion",fusion,flush=True)
    # Durable evidence that candidate selection preceded held acquisition.
    with gzip.open(a.dev_checkpoint,"xt") as f:json.dump(dict(source_sha256=source,development=dev,raw_best=raw,fusion_best=fusion,raw_trials=rt,fusion_trials=ft),f,separators=(",",":"),allow_nan=False)
    policies={"raw_fixed":SensoryPolicy("raw_scan_only",.75,.2),
              "raw_cal":SensoryPolicy("modal_fusion",raw["threshold"],raw["margin"],modal_weights=raw["weights"]),
              "fusion":SensoryPolicy("modal_fusion",fusion["threshold"],fusion["margin"],modal_weights=fusion["weights"])}
    held=acquire(RESERVE,HELD_NOISE,policies)
    assert runtime_source_sha256()==source
    result=dict(status="ACTUAL_NATIVE_SENSORY_MODAL_FUSION",source_sha256=source,development_seeds=DEV,reserve_seeds=RESERVE,
        development=dev,calibration=dict(raw_best=raw,fusion_best=fusion,raw_trials=rt,fusion_trials=ft),
        policies={k:asdict(v) for k,v in policies.items()},held=held,summary=summary(held),G3_tested=False,release_permitted=False)
    with gzip.open(a.out,"xt") as f:json.dump(result,f,separators=(",",":"),allow_nan=False)
    print("HELD summary",result["summary"],flush=True)
if __name__=="__main__":main()

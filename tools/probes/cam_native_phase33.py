"""Actual native pre-grid sensory anchor store and physical heldout completion."""
from __future__ import annotations
import argparse,copy,json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_write_trial,sensory_read_trial,select_ranked
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.cam_native_ca3_frontier import _arm_metrics,_aggregate

DEV=(229,233)
# Independent from pilot / previous continuous diagnostic reserve.
RESERVE=(257,263,269)
LOADS=(16,32,64)
NOISE=(0.,.25,.5)


def build(seed,load):
    h=Hippocampus(HippocampusCfg(n_ec=32,n_dg=128,n_ca3=128,ca3_steps=6),seed=seed)
    ec=np.random.default_rng(seed).normal(size=(load+8,32)).astype(np.float32)
    with sensory_write_trial(h,namespace=f"cam33-{seed}-{load}",count=load,disposable=True) as writes:
        for x in ec[:load]:
            h.step(torch.from_numpy(x),ach=.8,adenosine=0.,learn=True)
            h.reset_ca3_sequence()  # independent presentations, no inferred sequence
    if h.tick_n!=load or h.n_stored!=load or len(h.episodes)!=load:raise RuntimeError("Missing physical sensory training")
    bank=np.stack([(h._binarize(row[2])>0).numpy() for row in h.episodes])
    return h,ec,bank,writes


def anchor_identity(h):
    return data_sha256([h.w_ca3,h.w_ca3_assoc,h.w_ca3_seq,h.episodes,h.cam_sensory_anchors,
                        h.vsa_dht.episodes_vsa,h.vsa_dht.episode_slot_codes,h.n_stored])


def query_owner(h,queries,policy):
    c=copy.deepcopy(h);before=anchor_identity(c);tick=c.tick_n
    out=[]
    with sensory_read_trial(c,policy,disposable=True) as receipts:
        for x in queries:
            out.append(c.step(torch.from_numpy(x),ach=.8,adenosine=0.,learn=False))
    if anchor_identity(c)!=before or c.tick_n-tick!=len(queries) or len(receipts)!=len(queries):
        raise RuntimeError("Physical sensory query changed learning/owner identity")
    raw=[dict(**r,actual_mismatch=float(o.mismatch),actual_ca3_sha256=data_sha256(o.ca3)) for r,o in zip(receipts,out)]
    assert all(r["output_sha256"]==r["actual_ca3_sha256"] for r in raw)
    return raw


def queries(ec,seed,noise):
    return ec+noise*np.random.default_rng(seed+10000).normal(size=ec.shape).astype(np.float32)


def dev():
    rows=[]
    for seed in DEV:
        for load in LOADS:
            h,ec,bank,writes=build(seed,load)
            for noise in NOISE:
                observed=query_owner(h,queries(ec,seed,noise),SensoryPolicy("observe"))
                rows.append(dict(seed=seed,load=load,noise=noise,eids=[x["eid"] for x in writes],receipts=observed))
    return rows


def calibrate(rows,mode):
    candidates=[]
    for th in (.50,.60,.70,.75,.80,.85,.90,.95):
        for margin in (.0,.03,.05,.10,.15,.20):
            p=SensoryPolicy(mode,th,margin);correct=wrong=unknown=abstain=0
            for r in rows:
                for i,rec in enumerate(r["receipts"]):
                    eid=select_ranked(rec["ranks"][mode],p)
                    if eid is None:abstain+=1
                    elif i>=len(r["eids"]):unknown+=1
                    elif eid==r["eids"][i]:correct+=1
                    else:wrong+=1
            candidates.append(dict(policy=asdict(p),correct=correct,wrong=wrong,unknown=unknown,abstain=abstain))
    viable=[x for x in candidates if not x["wrong"] and not x["unknown"]]
    if not viable:raise RuntimeError("No safe DEV sensory policy")
    best=max(viable,key=lambda x:(x["correct"],x["policy"]["threshold"],x["policy"]["margin"]))
    return SensoryPolicy(**best["policy"]),dict(best=best,trials=candidates)


def summarize(rows,mode):
    strict=dict(correct=0,wrong=0,known_abstention=0,unknown_admitted=0,unknown_abstention=0,actual_ticks=0,candidate_hit=0)
    metrics=[]
    for r in rows:
        rec=r["arms"][mode];bank=np.array(r["bank"]);ids=r["eids"];known=len(ids)
        bits=np.array([x["returned_bits"] for x in rec]);raw=np.array([x["raw_bits"] for x in rec])
        metrics.append(_arm_metrics(bits,bank,raw,.95));strict["actual_ticks"]+=len(rec)
        for i,x in enumerate(rec):
            c=x["chosen_eid"]
            if i<known:
                strict["candidate_hit"]+=int(ids[i] in x["dht"]["top_episode_ids"])
                if c is None:strict["known_abstention"]+=1
                elif c==ids[i]:strict["correct"]+=1
                else:strict["wrong"]+=1
            elif c is None:strict["unknown_abstention"]+=1
            else:strict["unknown_admitted"]+=1
    return dict(identity=strict,bits=_aggregate(metrics))


def reserve(policies):
    rows=[]
    for seed in RESERVE:
        for load in LOADS:
            h,ec,bank,writes=build(seed,load)
            for noise in NOISE:
                q=queries(ec,seed,noise)
                arms={}
                for name,p in [("native",SensoryPolicy("native")),("centered",SensoryPolicy("centered"))]+list(policies.items()):
                    arms[name]=query_owner(h,q,p)
                # Prove native scoped observation behavior matches unscoped physical path.
                clone=copy.deepcopy(h)
                for x,r in zip(q,arms["native"]):
                    o=clone.step(torch.from_numpy(x),ach=.8,adenosine=0.,learn=False)
                    assert data_sha256(o.ca3)==r["actual_ca3_sha256"] and float(o.mismatch)==r["actual_mismatch"]
                rows.append(dict(seed=seed,load=load,noise=noise,bank=bank.astype(int).tolist(),
                    eids=[x["eid"] for x in writes],writes=writes,arms=arms,unique_target_codes=len({x.tobytes() for x in bank}),unscoped_native_equal=True))
            print("reserve",seed,load,flush=True)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error("Unused output")
    development=dev();policies={};cal={}
    for mode in ("raw_scan","grid_scan","dht_raw"):
        policies[mode],cal[mode]=calibrate(development,mode)
        print(mode,cal[mode]["best"],flush=True)
    rows=reserve(policies)
    aggregate={mode:summarize(rows,mode) for mode in ("native","centered","raw_scan","grid_scan","dht_raw")}
    print({k:(v["identity"],v["bits"]["bit_accuracy"]) for k,v in aggregate.items()},flush=True)
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_SENSORY_ANCHOR_DIAGNOSTIC_NOT_ACCEPTED",
         source_sha256=runtime_source_sha256(),dev_seeds=DEV,reserve_seeds=RESERVE,calibration=cal,development=development,
         reserve=rows,aggregate=aggregate,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()

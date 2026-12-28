"""Actual native CA3 target-blind per-bit guarded correction, fresh reserve."""
from __future__ import annotations
import argparse,base64,json
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import torch

from tools.probes.cam_native_phase17 import (collect,TRAIN,DEV,TEST,split_ids,calibrate,native_owner,
                                             actual_read,constant,WIDTH,THRESHOLD)
from tools.probes.cam_native_ca3_frontier import _arm_metrics,_aggregate,_ca3_receipt
from ziwago.research.cam_ca3_bitguard import (BitGuardRule,FEATURES,flip_features,fit_flip_rule,bitguard_trial)
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

RESERVE=(109,127,149,167,191)


def training_data(train):
    xs=[];ys=[]
    for r in train:
        n=len(r["bank"]);x,c=flip_features(r["trace"],float(r["cell"][0]/WIDTH))
        y=(r["cues"][:n]>0)!=(r["bank"]>0)
        xs.append(x[:n][c[:n]]);ys.append(y[c[:n]])
    return np.concatenate(xs),np.concatenate(ys)


def detached_metrics(rows,rule):
    metrics=[]
    for r in rows:
        mask,*_=rule.choose(r["trace"],float(r["cell"][0]/WIDTH))
        pred=(r["cues"]>0)^mask
        metrics.append(_arm_metrics(pred,r["bank"],r["cues"],THRESHOLD))
    return _aggregate(metrics)


def fit_guard(train,dev):
    X,y=training_data(train);candidates=[]
    for ridge in (.001,.01,.1,1.):
        base=fit_flip_rule(X,y,ridge=ridge)
        for threshold in (.5,.55,.6,.65,.7,.75,.9,1.,2.):
            rule=replace(base,threshold=threshold);m=detached_metrics(dev,rule)
            candidates.append((rule,ridge,m))
    eligible=[r for r in candidates if r[2]["unknown_false_admitted"]==0]
    if not eligible:raise RuntimeError("No DEV safe baseline")
    rule,ridge,m=max(eligible,key=lambda a:(a[2]["correct_known_bits"],-a[2]["unknown_false_admitted"],a[1],a[0].threshold))
    return rule,dict(train_candidates=len(X),train_target_error_count=int(y.sum()),dev=m,ridge=ridge,
                     trials=[dict(ridge=x[1],threshold=x[0].threshold,metrics=x[2]) for x in candidates])


def guarded_actual(h,cues,rule):
    prev=_ca3_receipt(h);rng=torch.random.get_rng_state().clone()
    outputs=[];records=[];nominal=[]
    with torch.no_grad(),bitguard_trial(h,rule,disposable=True) as trace:
        for q in cues:
            cue=torch.from_numpy(q.copy());out=h.ca3_retrieve(cue);rec=trace[-1]
            if rec["source"]!="guarded_cue":
                # A guard-domain failure must fall back to actual unmodified recurrence.
                nominal.append(out.numpy().copy())
            else:
                if rec["output_sha256"]!=data_sha256(out):raise RuntimeError("Native bitguard output mismatched receipt")
                nominal.append(np.asarray(rec["actual_terminal_bits"],dtype=np.float32))
            outputs.append(out.numpy().copy());records.append(dict(**rec,metrics=h.ca3_metrics()))
    if _ca3_receipt(h)!=prev or not torch.equal(rng,torch.random.get_rng_state()):raise RuntimeError("Guard changed native weights/clock/RNG")
    return np.stack(outputs),np.stack(nominal),records


def actual_cohort(rows,rule,prior,fixed):
    fixtures=[]
    for r in rows:
        h=native_owner(r);guard,nominal,receipts=guarded_actual(h,r["cues"],rule)
        adapt,adaptive_receipt=actual_read(h,prior,r["cues"])
        early,fixed_receipt=actual_read(h,constant(prior,fixed),r["cues"])
        arms=dict(cue=r["cues"],nominal=nominal,fixed=early,adaptive=adapt,guard=guard)
        # Explicit nonbinary control, no target. Guard must produce exact same
        # native terminal recurrence and publish an out-of-domain receipt.
        q=torch.from_numpy(r["cues"][0].copy())*.75
        expected=h.ca3_retrieve(q)
        with bitguard_trial(h,rule,disposable=True) as control:
            seen=h.ca3_retrieve(q)
        assert torch.equal(expected,seen) and control[-1]["source"]=="native_unmodified"
        fixtures.append(dict(seed=r["seed"],cell=r["cell"],bank=r["bank"].astype(int).tolist(),
            fixture=r["receipt"],arms={k:dict(bits=v.astype(int).tolist(),metrics=_arm_metrics(v,r["bank"],r["cues"],THRESHOLD)) for k,v in arms.items()},
            actual_receipts=receipts,nonbinary_control=control[-1],
            adaptive_steps=[x["selected_step"] for x in adaptive_receipt],
            fixed_steps=[x["selected_step"] for x in fixed_receipt],
            nominal_batched_equal=bool(np.array_equal(nominal,r["final"]))))
    aggregate={k:_aggregate([r["arms"][k]["metrics"] for r in fixtures]) for k in ("cue","nominal","fixed","adaptive","guard")}
    return dict(fixtures=fixtures,aggregate=aggregate)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cohort",choices=["historical","reserve","both"],default="both");a=p.parse_args()
    if a.out.exists():p.error("Unused output")
    train=collect(TRAIN);dev=collect(DEV)
    if split_ids(train)&split_ids(dev):raise RuntimeError("TRAIN/DEV identity overlap")
    rule,cal=fit_guard(train,dev);prior,fixed,_,prior_cal=calibrate(train,dev)
    print("locked DEV",cal["ridge"],rule.threshold,cal["dev"]["bit_accuracy"],cal["dev"]["unknown_false_admitted"],flush=True)
    out={}
    for name,seeds in (("historical",TEST),("reserve",RESERVE)):
        if a.cohort not in (name,"both"):continue
        rows=collect(seeds)
        if (split_ids(train)|split_ids(dev))&split_ids(rows):raise RuntimeError("TEST pattern identity overlap")
        if name=="reserve" and split_ids(collect(TEST))&split_ids(rows):raise RuntimeError("Historical/RESERVE bank identity overlap")
        out[name]=actual_cohort(rows,rule,prior,fixed)
        print(name,[(k,v["bit_accuracy"],v["exact_known_patterns"],v["unknown_false_admitted"]) for k,v in out[name]["aggregate"].items()],flush=True)
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_CA3_BITGUARD_DIAGNOSTIC_NOT_ACCEPTED",source_sha256=runtime_source_sha256(),
        train_seeds=TRAIN,dev_seeds=DEV,historical_seeds=TEST,reserve_seeds=RESERVE,rule=asdict(rule),features=FEATURES,calibration=cal,
        prior_rule=asdict(prior),prior_calibration=prior_cal,cohorts=out,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()

"""Cohort admission from scalar physical receipts, separate from learning.

No HELD panel is read here. Neither a witness identity nor a simulated
spike can earn promotion. A physically unchanged old response with zero
distinct pairs cannot qualify a previously acquired skill.
"""
from __future__ import annotations
import numpy as np

def arm_gate(panel,arm):
    rows=panel["rows"]
    if not rows:raise ValueError("empty calibration")
    ref=[r["metrics"]["base"] for r in rows];new=[r["metrics"][arm] for r in rows]
    delta=np.array([b["mean_score"]-a["mean_score"] for a,b in zip(ref,new,strict=True)])
    if not np.isfinite(delta).all():raise ValueError("nonfinite reward")
    gain=float(delta.mean())
    positive=len({r["phase"] for r,d in zip(rows,delta,strict=True) if d>1e-12})
    retained,total=map(int,np.sum([r["context_retention"][arm] for r in rows],axis=0))
    if not 0<=retained<=total:raise ValueError("context retention")
    avg=lambda k,p:float(np.mean([m[k] for m in p]))
    load0,load1=avg("load",ref),avg("load",new)
    debt0,debt1=avg("atp_drop",ref),avg("atp_drop",new)
    if not all(np.isfinite([load0,load1,debt0,debt1])) or min(load0,load1)<0:raise ValueError("metabolic receipt")
    # Pre-registered conservative average native load / ATP cost envelopes.
    # ATP recharge is not treated as an unlimited budget for expenditure.
    max_load=load0*1.03+1e-6
    max_atp=max(0.,debt0)*1.03+2e-5
    ok=bool(gain>1e-12 and positive>=2 and total>0 and retained==total and load1<=max_load and debt1<=max_atp)
    return dict(gain=gain,positive_phases=positive,context_sign_retained=retained,context_sign_available=total,
                load_before=load0,load_after=load1,load_limit=max_load,atp_debt_before=debt0,atp_debt_after=debt1,
                atp_debt_limit=max_atp,metabolic_ok=bool(load1<=max_load and debt1<=max_atp),calibrated=ok)

def prior_gate(panel,arm,sealed):
    if not sealed:return True,[]
    if panel is None:raise ValueError("prior replay absent")
    out=[]
    for group in sealed:
        rr=[r["retention"][arm] for r in panel["rows"] if r["group"]==group]
        if not rr:raise ValueError("missing sealed skill replay")
        d={k:sum(r[k] for r in rr) for k in ("spike_exact","mesh_exact","total","old_distinct_pairs")}
        d["group"]=group;d["exact_nonempty"]=bool(d["total"]>0 and d["old_distinct_pairs"]>0 and d["spike_exact"]==d["mesh_exact"]==d["total"])
        out.append(d)
    return all(r["exact_nonempty"] for r in out),out

def promotion(cal,old,sealed,changed,capacity_ok):
    fa=arm_gate(cal,"fast");co=arm_gate(cal,"compact")
    oldok,prior=prior_gate(old,"compact",sealed)
    fastok,fast_prior=prior_gate(old,"fast",sealed)
    ok=bool(changed and capacity_ok and fa["calibrated"] and co["calibrated"] and oldok and fastok)
    # Naive and hard are diagnostic controls; never select by their scores.
    return dict(admitted=ok,changed=bool(changed),capacity_ok=bool(capacity_ok),
                fast=fa,compact=co,prior=prior,fast_prior=fast_prior,old_ok=oldok,fast_old_ok=fastok,
                naive=arm_gate(cal,"naive"),hard=arm_gate(cal,"hard"))

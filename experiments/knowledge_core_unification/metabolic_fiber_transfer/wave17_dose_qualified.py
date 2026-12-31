"""Detached Wave17 S1 receipt preflight and equal-cap transfer comparator.

The legacy S1 archive remains untouched.  None of these functions performs a
native step or conveys authority to modify the organism.  Costs are squared
input L2 from the predeclared four-axis experiment, not physical energy.
"""
import numpy as np
from metabolic import (STATES, SEEDS, SCHEMA, SCOPE, P, Z, D, BUDGET, EPS,
                       Source, need, verify, verify_condition_receipt,
                       inverse, arr)


def preflight_owner(raw):
    """Check state scope before replay; digest pins are not authenticity proofs."""
    need(type(raw) is dict and set(raw)=={"seed","source","conditions","arms"},"owner receipt layout")
    need(type(raw["seed"]) is int and raw["seed"] in SEEDS,"declared owner")
    src=Source.decode(raw["source"])
    cs,arms=raw["conditions"],raw["arms"]
    need(type(cs) is dict and type(arms) is dict and set(cs)==set(arms)==set(STATES),"exact factorial state manifest")
    base=cs["base"]
    keys={"state","root","witness","start","anchor","masked_sha","atp","ado"}
    for state in STATES:
        c=cs[state]
        need(type(c) is dict and set(c)==keys,"condition receipt layout")
        need(type(c["start"]) is int and c["start"]>=0,"exact clock type")
        need(c["witness"]==src.witness,"condition must bind actual source witness")
        for k in ("atp","ado"):
            vals=c[k]
            need(type(vals) is list and len(vals)==Z and all(type(v) in (float,int) and np.isfinite(v) for v in vals),"finite chemistry receipt")
        verify_condition_receipt(c,base,state)
        need(type(arms[state]) is dict and bool(arms[state]),"state arm manifest")
    need(len({c["anchor"] for c in cs.values()})==len(STATES),"pairwise distinct chemical anchors")
    return raw


def verify_strict(raw):
    """Replay original S1 with stricter preflight and explicit positive baselines.

    Supports the archive verifier's streamed iterable of owners. The strict
    gain summary is additive; historical reported values remain unchanged.
    """
    need(type(raw) is dict and set(raw)=={"schema","scope","owners"},"factorial document layout")
    need(raw["schema"]==SCHEMA and raw["scope"]==SCOPE,"factorial scope")
    out=verify(dict(schema=SCHEMA,scope=SCOPE,owners=(preflight_owner(r) for r in raw["owners"])))
    def actual_gain(st):
        a,b=st["matched"],st["stale"]
        keys=("forward_weighted_residual","physical_mean_relative")
        return bool(st["predeclared_transfer_gain"] and all(b[k] is not None and b[k]>EPS for k in keys))
    out["strict_positive_baseline_gain"]={s:actual_gain(st) for s,st in out["summary"].items()}
    return out


def _rows(rows, target):
    """Check a single frozen catalogue; return original rows for stable rank."""
    need(type(rows) in (tuple,list) and bool(rows),"nonempty frozen catalogue")
    seen=set();frozen=[]
    for r in rows:
        need(type(r) in (tuple,list) and len(r)==5,"catalogue row")
        i,u,y,meta,cert=r
        need(type(i) is int and i>=0 and i not in seen,"distinct exact candidate IDs")
        seen.add(i)
        u=arr(u,(D,));y=arr(y,target.shape)
        need(np.sum(np.abs(u))<=BUDGET+1e-10,"catalogue bounded action")
        need(type(meta) is dict and type(cert) is bool,"catalogue metadata")
        frozen.append((i,u,y,meta.copy(),cert))
    return frozen


def compare_dose_cap(stale_rows, matched_rows, target):
    """Run the frozen stale predictor; constrain matched choices to its L2 cost.

    A missing/null stale plan provides no comparator.  No rescaling, no new
    candidates, no lookup of reference action/role, no cost slack, and no
    permission to actuate.  The historical unbounded comparison is untouched.
    """
    target=np.asarray(target,dtype=float)
    need(target.ndim==1 and bool(target.size) and np.isfinite(target).all(),"finite reference effect")
    s,m=_rows(stale_rows,target),_rows(matched_rows,target)
    need(len(s)==len(m) and all(a[0]==b[0] and np.array_equal(a[1],b[1]) for a,b in zip(s,m)),"same exact ordered catalogue")
    modes={P:{"stale":s,"matched":m}}
    stale=inverse(modes,target,"stale")
    out={"stale":stale,"matched":None,"eligible":0,"cost_cap":None,"status":"no_stale_comparator","runtime_authority":False}
    if stale["phase"] is None:return out
    u=np.asarray(stale["u"],dtype=float);cap=float(u@u)
    # Use the same scalar dot-product as the original inverse, not rounded
    # ranking costs or an epsilon, so the exact inequality survives replay.
    kept=[row for row in m if float(np.asarray(row[1],dtype=float)@np.asarray(row[1],dtype=float))<=cap]
    need(bool(kept),"stale action itself must remain in shared catalogue")
    match=inverse({P:{"matched":kept}},target,"matched")
    v=np.asarray(match["u"],dtype=float);cost=float(v@v)
    need(cost<=cap,"matched input cost cap")
    out.update(matched=match,eligible=len(kept),cost_cap=cap,matched_cost=cost,
               status="qualified_prediction" if match["permit"] else "unqualified_shadow_prediction")
    return out

"""Real held-participant numeric reliability, calibrated and equal coverage.

Independent FIT/CAL/HELD; model hyperparameters fixed from FIT. Leave
whole FIT participant groups. Every score receives the same CAL budget.
Fixed HELD rank-coverage comparison uses scores only, never HELD labels,
and is evaluation-only (not a deployment/admission threshold).
"""
from __future__ import annotations

import argparse,json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from scipy.stats import spearmanr
from .chart_influence import MODELS,SCORES,fit_influence,calibrate_gate
from .benchmark_hapt_cross_space import records,xy,fold,path_for,EDGES,SEEDS as HSEEDS,HAPT_SHA
from .benchmark_wisdm_interspace import arrays,SEEDS as WSEEDS
from .wisdm_interspace import VERSION,WISDM_SHA

def fit_models(X,Y,g,*,task,rank,reference=None):
    out={}
    for kind in MODELS:
        t0=perf_counter();m=fit_influence(X,Y,g,task=task,kind=kind,rank=rank,scale_reference=reference)
        out[kind]=(m,1000*(perf_counter()-t0))
    return out

def evaluate(models,cx,cy,cg,hx,hy,hg,*,tolerance,min_groups,meta):
    rows=[]
    tie=np.asarray([int(sha256(f"{meta['seed']}:{v}".encode()).hexdigest()[:12],16)for v in hg])
    for kind,(m,fit_ms)in models.items():
        if set(m.fit_groups)&(set(cg)|set(hg))or set(cg)&set(hg):raise AssertionError("independence")
        t0=perf_counter();cs=m.scores(cx);hs=m.scores(hx);ce=m.errors(cx,cy);he=m.errors(hx,hy)
        query_ms=1000*(perf_counter()-t0)
        # Direction-specific HELD diagnostics only. Rank basis is in
        # normalized full-FIT target coordinates, not true measured
        # complement; compare errors exclusively in represented directions.
        direction=[]
        if kind=="rank" and len(m.direction_support):
            Q=m.base.model.Q
            e=abs(((m.base.predict(hx)-hy)/m.base.ys)@Q.T)
            direction=[dict(min_support=s,held_mean_absolute_error=float(e[:,i].mean()),
                            fit_direction_scale=m.direction_fit_scale[i],
                            held_relative_absolute_error=float(e[:,i].mean()/m.direction_fit_scale[i]))
                       for i,s in enumerate(m.direction_support)]
        for score in SCORES:
            gate=calibrate_gate(cs[score],ce,cg,tolerance=tolerance,min_groups=min_groups,max_failure=.10)
            selected=np.zeros(len(hx),bool)if gate.threshold is None else hs[score]<=gate.threshold
            order=np.lexsort((tie,hs[score]));eq={}
            for fraction in (.5,.75,1.):
                k=max(1,int(np.floor(len(hx)*fraction)));ix=order[:k]
                eq[str(fraction)]=dict(served=k,correct=int(np.sum(he[ix]<=tolerance)),
                                        mean_error=float(np.mean(he[ix])))
            corr=None
            if np.ptp(hs[score])>1e-12 and np.ptp(he)>1e-12:
                v=spearmanr(hs[score],he).statistic
                if np.isfinite(v):corr=float(v)
            rows.append(dict(**meta,model=kind,score=score,fit_ms=fit_ms,query_ms=query_ms,
                fit_groups=len(m.fit_groups),fit_fraction=m.fraction,held_rows=len(hx),cal_rows=len(cx),
                total_correct=int(np.sum(he<=tolerance)),total_mean_error=float(np.mean(he)),
                cal_gate=asdict(gate),calibrated_served=int(selected.sum()),
                calibrated_correct=int(np.sum(selected&(he<=tolerance))),
                calibrated_mean_error=float(np.mean(he[selected]))if selected.any()else None,
                equal_coverage=eq,held_score_error_spearman=corr,
                direction_stability=direction,execution_permitted=False))
    return rows

def hapt(path):
    data,users=records(path);rows=[]
    for seed in HSEEDS:
        F,C,H=fold(users,seed);g=np.asarray(F)
        for edge in EDGES:
            X,Y=xy(data,F,(edge,));cx,cy=xy(data,C,(edge,));hx,hy=xy(data,H,(edge,))
            a,b=path_for(edge);ax,_=xy(data,F,(a,));_,by=xy(data,F,(b,))
            for scope,x,y in (("known",X,Y),("held_endpoint",ax,by)):
                models=fit_models(x,y,g,task="hapt",rank=1)
                rows.extend(evaluate(models,cx,cy,C,hx,hy,H,tolerance=30.,min_groups=3,
                     meta=dict(dataset="hapt",seed=seed,scope=scope,edge=edge)))
    return rows

def wisdm(doc):
    if doc["version"]!=VERSION or doc["inner_sha"]!=WISDM_SHA:raise ValueError("pinned descriptors")
    g,act,data=arrays(doc);users=sorted(set(g));activities=sorted(set(act));rows=[]
    for seed in WSEEDS:
        rng=np.random.default_rng(seed);u=rng.permutation(users);aid=rng.permutation(activities)
        F,C,H=tuple(map(int,u[:20])),tuple(map(int,u[20:35])),tuple(map(int,u[35:]))
        known=tuple(map(str,aid[:12]));fi=np.flatnonzero(np.isin(g,F)&np.isin(act,known))
        ci=np.flatnonzero(np.isin(g,C));hi=np.flatnonzero(np.isin(g,H))
        for src,dst in (("phone","watch"),("watch","phone")):
            X=data[src,"invariant"].mean(axis=1);Y=data[dst,"invariant"].mean(axis=1)
            gm=fit_models(X[fi],Y[fi],g[fi],task="wisdm",rank=2)
            for activity in activities:
                f=fi[act[fi]==activity];c=ci[act[ci]==activity];h=hi[act[hi]==activity]
                if not len(h):continue
                scope="global_known"if activity in known else "global_held_activity"
                meta=dict(dataset="wisdm",seed=seed,scope=scope,activity=activity,device=src)
                rows.extend(evaluate(gm,X[c],Y[c],g[c],X[h],Y[h],g[h],
                                     tolerance=1.5,min_groups=6,meta=meta))
                if activity in known and len(set(g[f]))>=5:
                    lm=fit_models(X[f],Y[f],g[f],task="wisdm",rank=2,
                                   reference=(X[fi],Y[fi],g[fi]))
                    rows.extend(evaluate(lm,X[c],Y[c],g[c],X[h],Y[h],g[h],
                                          tolerance=1.5,min_groups=6,meta={**meta,"scope":"local_known"}))
    return rows

def summarize(rows):
    out=[]
    key=lambda r:(r["dataset"],r["scope"],r.get("device",""),r["model"],r["score"])
    for k in sorted(set(map(key,rows))):
        rr=[r for r in rows if key(r)==k];served=sum(r["calibrated_served"]for r in rr)
        cr=[r["held_score_error_spearman"]for r in rr if r["held_score_error_spearman"] is not None]
        out.append(dict(dataset=k[0],scope=k[1],device=k[2],model=k[3],score=k[4],panels=len(rr),
                        held=sum(r["held_rows"]for r in rr),calibrated_served=served,
                        calibrated_correct=sum(r["calibrated_correct"]for r in rr),
                        calibrated_refused=sum(r["cal_gate"]["threshold"]is None for r in rr),
                        median_spearman=median(cr)if cr else None,spearman_panels=len(cr)))
        out[-1]["equal_coverage"]={f:dict(served=sum(r["equal_coverage"][f]["served"]for r in rr),
            correct=sum(r["equal_coverage"][f]["correct"]for r in rr),
            mean_error=sum(r["equal_coverage"][f]["mean_error"]*r["equal_coverage"][f]["served"]for r in rr)/
            sum(r["equal_coverage"][f]["served"]for r in rr))for f in ("0.5","0.75","1.0")}
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True)
    p.add_argument("--descriptors",type=Path,required=True);a=p.parse_args()
    doc=json.loads(a.descriptors.read_bytes());rows=hapt(a.hapt)
    print("HAPT complete",file=__import__("sys").stderr,flush=True)
    rows+=wisdm(doc);print("WISDM complete",file=__import__("sys").stderr,flush=True)
    print(json.dumps(dict(version="goa.chart-influence.v1",rows=rows,summary=summarize(rows),
        hapt_sha=HAPT_SHA,wisdm_descriptor_sha=sha256(json.dumps(doc,sort_keys=True,allow_nan=False).encode()).hexdigest()),
        sort_keys=True,indent=2,allow_nan=False))

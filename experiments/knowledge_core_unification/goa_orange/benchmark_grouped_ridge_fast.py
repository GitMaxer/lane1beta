"""Actual grouped FIT-CV speed and strict final numerical map parity.

HAPT/WISDM real participant groups; actual HKB current source extraction
for controlled generated support fixtures. Neither CAL nor HELD enters
selection, no new authority receipt. HKB-scope numeric digest is audit-only.
"""
from __future__ import annotations

import argparse,json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from .grouped_ridge_fast import select_grouped_fast,strict_group_scores,GroupedRidgeSelection
from .benchmark_hapt_cross_space import records,xy,fold,EDGES,SEEDS as HSEEDS,HAPT_SHA
from .benchmark_wisdm_interspace import arrays,weights,moments,grouped_select,shuffle,SEEDS as WSEEDS
from .wisdm_interspace import VERSION,WISDM_SHA
from .test_cross_space_ranked import rectangular_world
from .cross_space import extract
from .cross_space_ranked import coalesce_groups

def reference_digest(M,t,f,n):
    r=GroupedRidgeSelection(M,t,f,(),n,0,0,0,0,0,0,None)
    return r.map_digest

def compare(X,Y,g,*,repeat=3,scope_digest=None,held=None,max_workspace_bytes=16<<20):
    timings={k:[]for k in ("strict","solve","spectral")}
    n=len(set(g));ref_scores=strict_group_scores(X,Y,g)if len(g)>n else None
    results={}
    for i in range(repeat):
        order=("strict","solve","spectral")if i%3==0 else (("spectral","strict","solve")if i%3==1 else ("solve","spectral","strict"))
        for method in order:
            t0=perf_counter()
            if method=="strict":M,t,f=grouped_select(X,Y,g)
            else:results[method]=select_grouped_fast(X,Y,g,solver=method,max_workspace_bytes=max_workspace_bytes)
            timings[method].append(1000*(perf_counter()-t0))
        digest=reference_digest(M,t,f,n)
        for method,r in results.items():
            assert r.fraction==f and r.map_digest==digest and np.array_equal(r.matrix,M) and np.array_equal(r.origin,t)
            # Same group-held numeric final inference with frozen selected
            # map; no HKB execution permission implied.
            if held is not None:assert np.array_equal(held@M+t,held@r.matrix+r.origin)
    out=dict(n=len(g),groups=n,source_width=X.shape[1],target_width=Y.shape[1],repeat=repeat,
             fraction=f,map_digest=digest,exact_final=True,max_workspace_bytes=max_workspace_bytes,strict_ms=median(timings["strict"]),
             group_cv_reference_fits=len(set(g))*8 if len(g)>n else None)
    if scope_digest is not None:
        # Component-only audit digest binds the exact extracted FIT scope,
        # exact ordered component assignments and bitwise final map.
        out["fixture_scope_receipt"]=sha256(json.dumps((scope_digest,tuple(map(int,g)),digest),
                            separators=(",",":")).encode()).hexdigest()
    for name,r in results.items():
        out[name]=dict(ms=median(timings[name]),speedup=out["strict_ms"]/median(timings[name]),
                       reason=r.fallback_reason,stats_groups=r.stats_groups,positive_solves=r.positive_solves,
                       eigen_fits=r.eigen_fits,zero_fits=r.zero_fits,strict_fallback_cv_fits=r.reference_group_cv_fits,
                       workspace=r.logical_workspace_bytes,
                       max_score_abs_diff=None if ref_scores is None else float(np.max(abs(np.asarray(r.scores)-ref_scores))))
    return out

def hapt(path):
    data,users=records(path);rows=[]
    for seed in HSEEDS:
        F,C,H=fold(users,seed);t0=perf_counter()
        # Real multiple contexts per participant, no prediction-quality
        # assertion for this deliberately pooled numeric stress.
        tr=[xy(data,F,(e,))for e in EDGES]
        X,Y=np.concatenate([a for a,_ in tr]),np.concatenate([b for _,b in tr])
        g=np.tile(F,len(EDGES));held=np.concatenate([xy(data,H,(e,))[0]for e in EDGES])
        setup=1000*(perf_counter()-t0)
        row=compare(X,Y,g,held=held);rows.append(dict(dataset="hapt",seed=seed,case="pooled_multirow",setup_ms=setup,hkb_calls=0,**row))
        for e in EDGES:
            t0=perf_counter();X,Y=xy(data,F,(e,));held,_=xy(data,H,(e,));setup=1000*(perf_counter()-t0)
            row=compare(X,Y,np.asarray(F),held=held,repeat=2)
            rows.append(dict(dataset="hapt",seed=seed,case="one_row_reference",edge=e,setup_ms=setup,hkb_calls=0,**row))
    return rows

def wisdm(doc):
    if doc["version"]!=VERSION or doc["inner_sha"]!=WISDM_SHA:raise ValueError("pinned descriptors")
    user,act,data=arrays(doc);users=sorted(set(user));activities=sorted(set(act));rows=[]
    for seed in WSEEDS:
        rng=np.random.default_rng(seed);u=rng.permutation(users);aa=rng.permutation(activities)
        fi=np.flatnonzero(np.isin(user,u[:20])&np.isin(act,aa[:12]));hi=np.flatnonzero(np.isin(user,u[35:]))
        for source,target in (("phone","watch"),("watch","phone")):
            t0=perf_counter();X0=data[source,"invariant"].mean(axis=1);Y0=data[target,"invariant"].mean(axis=1)
            w=weights(user[fi]);xm,xs=moments(X0[fi],w);ym,ys=moments(Y0[fi],w)
            X=(X0[fi]-xm)/xs;Y=(Y0[fi]-ym)/ys;g=user[fi];held=(X0[hi]-xm)/xs
            setup=1000*(perf_counter()-t0)
            for name,y in (("matched",Y),("within_context_shuffle",shuffle(Y,act[fi],seed))):
                row=compare(X,y,g,held=held);rows.append(dict(dataset="wisdm",seed=seed,case=name,device=source,setup_ms=setup,hkb_calls=0,**row))
    return rows

def hkb():
    rows=[]
    for seed in (619,631):
        for ds,dt in ((6,4),(8,12),(64,64),(64,128)):
            for nf,cluster in ((16,2),(24,3),(48,4)):
                b,s,a,f,c,h,*_=rectangular_world(seed,ds=ds,dt=dt,nfit=nf,ncal=6,
                    low_intrinsic=True,noise=.008,fit_cluster=cluster)
                before=b.dumps();t0=perf_counter()
                read=extract(b,(replace(s[0],packets=s[0].packets[:nf]),replace(s[1],packets=s[1].packets[:nf])))
                sr,tr=read.region("source"),read.region("target")
                X,Y=(np.asarray([r.point(k).coordinate for k in f])for r in (sr,tr))
                G=np.asarray(coalesce_groups(sr,tr,f));setup=1000*(perf_counter()-t0)
                row=compare(X,Y,G,repeat=2,scope_digest=read.digest)
                rows.append(dict(dataset="hkb",seed=seed,case=f"{ds}to{dt}",cluster=cluster,setup_ms=setup,hkb_calls=read.hkb_calls,**row))
                assert b.dumps()==before
    return rows

def large(max_workspace_bytes=16<<20):
    rows=[]
    for seed in (317,331):
        for n,d,q,m in ((32,12,12,16),(64,12,12,16),(64,64,64,8),(64,64,128,8),(64,128,128,4)):
            rng=np.random.default_rng(seed);g=np.repeat(np.arange(n),m);t0=perf_counter()
            X=rng.normal(size=(len(g),d));Y=X@rng.normal(size=(d,q))/np.sqrt(d)+rng.normal(size=(len(g),q))
            setup=1000*(perf_counter()-t0)
            row=compare(X,Y,g,repeat=2,max_workspace_bytes=max_workspace_bytes);rows.append(dict(dataset="synthetic",seed=seed,case=f"{d}to{q}",setup_ms=setup,hkb_calls=0,**row))
    return rows

def summarize(rows):
    out=[]
    for dataset,case in sorted({(r["dataset"],r["case"])for r in rows}):
        rr=[r for r in rows if r["dataset"]==dataset and r["case"]==case]
        out.append(dict(dataset=dataset,case=case,panels=len(rr),exact_comparisons=2*sum(r["repeat"]for r in rr),
                        hkb_calls=sum(r["hkb_calls"]for r in rr),strict_median_ms=median(r["strict_ms"]for r in rr),
                        setup_median_ms=median(r["setup_ms"]for r in rr),
                        solvers={m:dict(median_ms=median(r[m]["ms"]for r in rr),median_speedup=median(r[m]["speedup"]for r in rr),
                            total_speedup=sum(r["strict_ms"]for r in rr)/sum(r[m]["ms"]for r in rr),
                            including_setup_median_speedup=median((r["strict_ms"]+r["setup_ms"])/(r[m]["ms"]+r["setup_ms"])for r in rr),
                            max_score_abs_diff=max((r[m]["max_score_abs_diff"]for r in rr if r[m]["max_score_abs_diff"]is not None),default=None),
                            workspaces_max=max(r[m]["workspace"]for r in rr),fallbacks=sum(r[m]["reason"]is not None for r in rr))
                            for m in ("solve","spectral")}))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True)
    p.add_argument("--descriptors",type=Path,required=True);a=p.parse_args()
    doc=json.loads(a.descriptors.read_bytes());rows=[]
    for label,fun in (("hapt",lambda:hapt(a.hapt)),("wisdm",lambda:wisdm(doc)),("hkb",hkb),("large",large)):
        rows.extend(fun());print(label+" complete",file=__import__("sys").stderr,flush=True)
    print(json.dumps(dict(version="goa.grouped-ridge-fast.v1",rows=rows,summary=summarize(rows),
       hapt_sha=HAPT_SHA,wisdm_descriptor_sha=sha256(json.dumps(doc,sort_keys=True,allow_nan=False).encode()).hexdigest()),
       sort_keys=True,indent=2,allow_nan=False))

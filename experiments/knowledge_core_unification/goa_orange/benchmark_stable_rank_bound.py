"""Convex mixture upper obstruction on actual CSA16 FIT rowspaces.

No CAL/HELD numeric data enter bound search; compare known stable lower
rank to old per-fold upper and independently verified mixture upper.
Actual HAPT/WISDM pinned participant FIT families and controlled HKB
source-current fixture support. The certificate is geometric only.
"""
from __future__ import annotations

import argparse,json,lzma
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from .stable_subspace import select_stable_subspace
from .stable_rank_bound import search_rank_upper,verify_upper_certificate
from .benchmark_stable_subspace import fold_bases,THRESHOLD
from .chart_influence import fit_influence
from .benchmark_hapt_cross_space import records,xy,fold,path_for,EDGES,SEEDS as HSEEDS,HAPT_SHA
from .benchmark_wisdm_interspace import arrays,SEEDS as WSEEDS
from .wisdm_interspace import VERSION,WISDM_SHA
from .test_cross_space_ranked import rectangular_world
from .cross_space_ranked import align_ranked
from .cross_space_influence import build_rank_influence

def proof(q,folds,*,meta,threshold=.80):
    t0=perf_counter();sub=select_stable_subspace(q,folds,threshold=threshold)
    selection_ms=1000*(perf_counter()-t0);t0=perf_counter()
    p=search_rank_upper(q,folds,threshold=threshold,known_feasible_rank=sub.rank,early_stop=False)
    search_ms=1000*(perf_counter()-t0);t0=perf_counter()
    verify=verify_upper_certificate(q,folds,p.certificate,expected_threshold=threshold)
    verify_ms=1000*(perf_counter()-t0);assert verify
    c=p.certificate
    # Compare against previous strongest exact lower stable rank bound.
    # An analytic 2D envelope sometimes proved a smaller rank than convex
    # mixture can (relaxation gaps are genuine). Preserve the stronger
    # proven prior upper, not replace by weaker result.
    combined=min(sub.rank_upper_bound,p.final_upper)
    assert combined>=sub.rank
    return dict(**meta,base_rank=len(q),fold_groups=len(folds),stable_rank=sub.rank,
            old_upper=sub.rank_upper_bound,old_maximal=sub.optimal_rank_certified,
            individual_upper=p.individual_upper,mean_upper=p.mean_upper,pair_upper=p.pair_upper,
            mixture_upper=p.final_upper,combined_upper=combined,remaining_gap=combined-sub.rank,
            mixture_gap=p.unresolved_rank_gap,method=p.winning_method,candidates=p.candidates_evaluated,
            pair_candidates=p.pair_candidates,descent_candidates=p.descent_candidates,
            selection_ms=selection_ms,search_ms=search_ms,verify_ms=verify_ms,verified=verify,
            certificate=dict(digest=c.digest,input_digest=c.input_digest,threshold=c.threshold,
                upper_bound=c.upper_bound,weights_counts=c.weights_counts,mixture_eigenvalues=c.mixture_eigenvalues,
                obstructed_coefficients=c.obstructed_coefficients.tolist(),tail_rayleigh_upper=c.tail_rayleigh_upper,
                numerical_margin=c.numerical_margin),execution_permitted=False)

def one(X,Y,g,*,task,rank,reference=None,meta):
    base=fit_influence(X,Y,g,task=task,kind="rank",rank=rank,scale_reference=reference)
    return proof(base.base.model.Q,fold_bases(base),meta=meta)

def hapt(path):
    data,users=records(path);rows=[]
    for seed in HSEEDS:
        F,_,_=fold(users,seed);g=np.asarray(F)
        for e in EDGES:
            X,Y=xy(data,F,(e,));a,b=path_for(e);ax,_=xy(data,F,(a,));_,by=xy(data,F,(b,))
            for scope,x,y in (("known",X,Y),("held_endpoint",ax,by)):
                rows.append(one(x,y,g,task="hapt",rank=2,meta=dict(dataset="hapt",seed=seed,scope=scope,edge=e)))
    return rows

def wisdm(doc):
    if doc["version"]!=VERSION or doc["inner_sha"]!=WISDM_SHA:raise ValueError("pinned descriptors")
    g,act,data=arrays(doc);users=sorted(set(g));activities=sorted(set(act));rows=[]
    for seed in WSEEDS:
        rng=np.random.default_rng(seed);u=rng.permutation(users);aid=rng.permutation(activities)
        F=u[:20];known=tuple(map(str,aid[:12]));fi=np.flatnonzero(np.isin(g,F)&np.isin(act,known))
        for src,dst in (("phone","watch"),("watch","phone")):
            X=data[src,"invariant"].mean(axis=1);Y=data[dst,"invariant"].mean(axis=1)
            rows.append(one(X[fi],Y[fi],g[fi],task="wisdm",rank=4,
                            meta=dict(dataset="wisdm",seed=seed,scope="global",device=src)))
            for activity in known:
                f=fi[act[fi]==activity]
                if len(set(g[f]))>=5:
                    rows.append(one(X[f],Y[f],g[f],task="wisdm",rank=min(4,len(set(g[f]))-3),
                      reference=(X[fi],Y[fi],g[fi]),
                      meta=dict(dataset="wisdm",seed=seed,scope="local_known",device=src,activity=activity)))
    return rows

def hkb():
    rows=[]
    for seed in (619,631,643,659):
        for ds,dt in ((6,4),(8,12),(64,64)):
            for rank in (2,3):
                for intrinsic,noise in ((True,.008),(False,.025)):
                    b,s,a,f,c,h,*_=rectangular_world(seed,ds=ds,dt=dt,nfit=24,ncal=6,nhold=12,
                         fit_cluster=2,low_intrinsic=intrinsic,noise=noise)
                    before=b.dumps();m=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                            ranks=(rank,),tolerance=.10,min_cal_coverage=.20)
                    if m.candidate is None:continue
                    m=m.candidate;influence=build_rank_influence(m)
                    rows.append(proof(m.map.Q,tuple(f.Q for f in influence.folds),meta=dict(dataset="hkb",seed=seed,
                        scope="controlled",source_width=ds,target_width=dt,requested_rank=rank,low_intrinsic=intrinsic,
                        noise=noise,base_support_digest=m.support_digest)))
                    assert b.dumps()==before
    return rows

def summarize(rows):
    out=[]
    for dataset,scope in sorted({(r["dataset"],r["scope"])for r in rows}):
        rr=[r for r in rows if r["dataset"]==dataset and r["scope"]==scope]
        out.append(dict(dataset=dataset,scope=scope,families=len(rr),verified=sum(r["verified"]for r in rr),
            prior_rank_proven=sum(r["old_upper"]==r["stable_rank"]for r in rr),
            new_rank_proven=sum(r["combined_upper"]==r["stable_rank"]for r in rr),
            improved=sum(r["combined_upper"]<r["old_upper"]for r in rr),
            mixture_improved=sum(r["mixture_upper"]<r["individual_upper"]for r in rr),
            remaining_gap=sum(r["remaining_gap"]for r in rr),
            mean_closures=sum(r["mean_upper"]==r["stable_rank"]<r["old_upper"]for r in rr),
            pair_closures=sum(r["pair_upper"]==r["stable_rank"]<r["mean_upper"]for r in rr),
            descent_closures=sum(r["mixture_upper"]==r["stable_rank"]<r["pair_upper"]for r in rr),
            median_search_ms=median(r["search_ms"]for r in rr),max_search_ms=max(r["search_ms"]for r in rr),
            median_verify_ms=median(r["verify_ms"]for r in rr),max_candidates=max(r["candidates"]for r in rr)))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True)
    p.add_argument("--descriptors",type=Path,required=True);p.add_argument("--prior",type=Path,required=True)
    a=p.parse_args();doc=json.loads(a.descriptors.read_bytes());rows=[]
    for label,fun in (("hapt",lambda:hapt(a.hapt)),("wisdm",lambda:wisdm(doc)),("hkb",hkb)):
        rows.extend(fun());print(label+" complete",file=__import__("sys").stderr,flush=True)
    prior=json.loads(lzma.decompress(a.prior.read_bytes()))["rows"]
    key=lambda r:(r["dataset"],r["seed"],"global"if r["scope"].startswith("global")else r["scope"],
                  r.get("device"),r.get("edge"),r.get("activity")if r["scope"]=="local_known"else None)
    lookup={key(r):r for r in prior if r["arm"]=="arbitrary"}
    for r in rows:
        if r["dataset"]=="hkb":continue
        old=lookup[key(r)];assert (r["stable_rank"],r["old_upper"])==(old["selected_rank"],old["rank_upper_bound"])
    print(json.dumps(dict(version="goa.stable-rank-bound.v1",rows=rows,summary=summarize(rows),
       hapt_sha=HAPT_SHA,wisdm_descriptor_sha=sha256(json.dumps(doc,sort_keys=True,allow_nan=False).encode()).hexdigest()),
       sort_keys=True,indent=2,allow_nan=False))

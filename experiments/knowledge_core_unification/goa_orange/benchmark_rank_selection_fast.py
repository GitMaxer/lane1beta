"""Exact strict-vs-fast FIT group selector on three prior source families.

Actual WISDM/HAPT descriptors and actual HKB support query fixtures.
Numerical selection timings only, setup and authoritative HKB reads
separately measured. Always compare exact FIT scores and family map digest.
"""
from __future__ import annotations

import argparse,json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from .reduced_rank_interspace import select_rank_family,FRACTIONS
from .rank_selection_fast import select_rank_family_fast
from .benchmark_wisdm_interspace import arrays,weights,moments,grouped_select,shuffle,SEEDS as WSEEDS
from .wisdm_interspace import VERSION,WISDM_SHA
from .benchmark_hapt_cross_space import records,xy,fold,path_for,EDGES,SEEDS as HSEEDS,HAPT_SHA
from .test_cross_space_ranked import rectangular_world
from .cross_space import extract
from .cross_space_ranked import coalesce_groups


def compare(X,Y,g,*,ranks,fractions=FRACTIONS,kind="ridge",repeat=3):
    timings={"strict":[],"fast":[],"dense":[]}
    dense=None
    for i in range(repeat):
        order=("strict","fast","dense")if i%2 else ("dense","fast","strict")
        for method in order:
            t0=perf_counter()
            if method=="strict":
                a=select_rank_family(X,Y,g,ranks=ranks,fractions=fractions,kind=kind)
            elif method=="fast":
                fast=select_rank_family_fast(X,Y,g,ranks=ranks,fractions=fractions,kind=kind)
            else:
                M,t,f=grouped_select(X,Y,g)
                dense=(M,t,f)
            timings[method].append(perf_counter()-t0)
        b=fast.selection
        assert a.fit_group_scores==b.fit_group_scores and a.fit_group_count==b.fit_group_count
        assert a.best_rank.digest==b.best_rank.digest and a.one_se_rank.digest==b.one_se_rank.digest
        assert tuple(m.digest for m in a.per_rank)==tuple(m.digest for m in b.per_rank)
    groups=len(set(g))
    s,f,d=(median(timings[k])for k in ("strict","fast","dense"))
    return dict(n=len(X),source_width=X.shape[1],target_width=Y.shape[1],fit_groups=groups,
                kind=kind,rank_grid=ranks,rank=a.best_rank.requested_rank,compact_rank=a.one_se_rank.requested_rank,
                best_fraction=a.best_rank.fraction,compact_fraction=a.one_se_rank.fraction,
                score_and_map_exact=True,repeat=repeat,fallback=fast.fallback_reason,
                strict_ms=1000*s,fast_ms=1000*f,dense_ms=1000*d,speedup=s/f,
                strict_private_maps=groups*len(ranks)*len(fractions),
                fast_private_candidates=fast.private_cv_candidates,
                fast_shared_basis_checks=fast.shared_basis_checks,
                final_strict_maps=fast.final_strict_maps,
                best_bytes=a.best_rank.map_bytes,compact_bytes=a.one_se_rank.map_bytes,
                dense_bytes=dense[0].nbytes+dense[1].nbytes)


def wisdm(doc):
    if doc["version"]!=VERSION or doc["inner_sha"]!=WISDM_SHA:
        raise ValueError("pinned descriptors")
    user,act,data=arrays(doc);users=sorted(set(user));activities=sorted(set(act));rows=[]
    for seed in WSEEDS:
        rng=np.random.default_rng(seed);us=rng.permutation(users);aa=rng.permutation(activities)
        fi=np.flatnonzero(np.isin(user,us[:20])&np.isin(act,aa[:12]))
        for source,target in (("phone","watch"),("watch","phone")):
            t0=perf_counter()
            X0=data[source,"invariant"].mean(axis=1);Y0=data[target,"invariant"].mean(axis=1)
            w=weights(user[fi]);xm,xs=moments(X0[fi],w);ym,ys=moments(Y0[fi],w)
            X=(X0[fi]-xm)/xs;Y=(Y0[fi]-ym)/ys;G=user[fi]
            setup_ms=1000*(perf_counter()-t0)
            for name,y,kind,frac in (("matched",Y,"ridge",FRACTIONS),
                ("shuffled",shuffle(Y,act[fi],seed),"ridge",FRACTIONS),("isometry",Y,"isometry",(0.,))):
                row=compare(X,y,G,ranks=(1,2,3,4,6),fractions=frac,kind=kind)
                rows.append(dict(dataset="wisdm",seed=seed,case=name,device=source,
                                 source_setup_ms=setup_ms,hkb_calls=0,**row))
    return rows


def hapt(path):
    data,users=records(path);rows=[]
    for seed in HSEEDS:
        F,_,_=fold(users,seed);g=np.asarray(F)
        for edge in EDGES:
            t0=perf_counter()
            X,Y=xy(data,F,(edge,));a,b=path_for(edge)
            p0,_=xy(data,F,(a,));_,p1=xy(data,F,(b,))
            setup_ms=1000*(perf_counter()-t0)
            for name,x,y in (("known",X,Y),("endpoint",p0,p1)):
                row=compare(x,y,g,ranks=(1,2,3),repeat=2)
                rows.append(dict(dataset="hapt",seed=seed,case=name,edge=edge,
                                 source_setup_ms=setup_ms,hkb_calls=0,**row))
    return rows


def hkb():
    rows=[]
    for seed in (619,631):
        for ds,dt in ((6,4),(8,12),(64,64),(64,128)):
            for nfit,cluster in ((16,1),(24,2),(48,1)):
                b,s,a,f,c,h,*_=rectangular_world(seed,ds=ds,dt=dt,nfit=nfit,ncal=6,
                    low_intrinsic=True,noise=.008,fit_cluster=cluster)
                before=b.dumps()
                t0=perf_counter()
                # Exact authoritative HKB FIT scope only; no CAL/HELD query.
                read=extract(b,(replace(s[0],packets=s[0].packets[:nfit]),
                                replace(s[1],packets=s[1].packets[:nfit])))
                sr,tr=read.region("source"),read.region("target")
                X,Y=(np.asarray([r.point(k).coordinate for k in f])for r in (sr,tr))
                G=np.asarray(coalesce_groups(sr,tr,f));setup_ms=1000*(perf_counter()-t0)
                row=compare(X,Y,G,ranks=(1,2,3),repeat=2)
                rows.append(dict(dataset="hkb",seed=seed,case=f"{ds}to{dt}",cluster=cluster,
                                 source_setup_ms=setup_ms,hkb_calls=read.hkb_calls,**row))
                assert b.dumps()==before
    return rows


def summarize(rows):
    groups=[]
    for dataset in ("wisdm","hapt","hkb"):
        for case in sorted({r["case"]for r in rows if r["dataset"]==dataset}):
            rr=[r for r in rows if r["dataset"]==dataset and r["case"]==case]
            groups.append(dict(dataset=dataset,case=case,panels=len(rr),exact=sum(r["score_and_map_exact"]for r in rr),
                comparisons=sum(r["repeat"]for r in rr),fallbacks=sum(r["fallback"]is not None for r in rr),
                strict_median_ms=median(r["strict_ms"]for r in rr),
                fast_median_ms=median(r["fast_ms"]for r in rr),
                dense_median_ms=median(r["dense_ms"]for r in rr),
                median_speedup=median(r["speedup"]for r in rr),
                median_source_setup_ms=median(r["source_setup_ms"]for r in rr),
                fast_win_panels=sum(r["speedup"]>1 for r in rr),
                median_including_setup_speedup=median((r["strict_ms"]+r["source_setup_ms"])/(r["fast_ms"]+r["source_setup_ms"])for r in rr),
                hkb_calls=sum(r["hkb_calls"]for r in rr)))
    return groups


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--descriptors",type=Path,required=True);p.add_argument("--hapt",type=Path,required=True)
    a=p.parse_args()
    t0=perf_counter();doc=json.loads(a.descriptors.read_bytes());wisdm_load_s=perf_counter()-t0
    rows=wisdm(doc)+hapt(a.hapt)+hkb()
    print(json.dumps(dict(version="goa.rank-selection-fast.benchmark.v1",
        wisdm_descriptor_sha=sha256(json.dumps(doc,sort_keys=True,allow_nan=False).encode()).hexdigest(),
        hapt_archive_sha=HAPT_SHA,wisdm_descriptor_load_s=wisdm_load_s,rows=rows,summary=summarize(rows)),
        sort_keys=True,indent=2,allow_nan=False))

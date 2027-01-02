"""Empirical group-statistic reduced-rank CV vs exact strong CSA09.

Uses CSA13's source panels, same actual HKB current FIT scope and real
participant splits. Exact selected FIT score tuples, rank, lambda, maps,
and a scope-qualified audit digest (not source authority). Direct full
ridge is a distinct, strong compute control.
"""
from __future__ import annotations

import argparse,json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from . import benchmark_grouped_ridge_fast as sources
from .grouped_rank_fast import select_grouped_rank_fast
from .rank_selection_fast import select_rank_family_fast
from .reduced_rank_interspace import select_rank_family
from .benchmark_wisdm_interspace import grouped_select

def compare(X,Y,g,*,repeat=2,scope_digest=None,held=None,max_workspace_bytes=16<<20):
    d=min(X.shape[1],Y.shape[1])
    ranks=tuple(k for k in (1,2,3,4,6,8)if k<=d)
    if d>16:ranks=(1,2,3,4,6,8)
    timings={k:[]for k in ("csa09","grouped","direct")}
    for i in range(repeat):
        order=("csa09","grouped","direct")if i%2==0 else ("direct","grouped","csa09")
        for method in order:
            t0=perf_counter()
            if method=="csa09":a=select_rank_family_fast(X,Y,g,ranks=ranks)
            elif method=="grouped":b=select_grouped_rank_fast(X,Y,g,ranks=ranks,max_workspace_bytes=max_workspace_bytes)
            else:M,t,f=grouped_select(X,Y,g)
            timings[method].append(1000*(perf_counter()-t0))
        c=a.selection;e=b.selection
        assert c.fit_group_scores==e.fit_group_scores
        assert c.fit_group_count==e.fit_group_count
        assert c.best_rank.digest==e.best_rank.digest and c.one_se_rank.digest==e.one_se_rank.digest
        assert tuple(m.digest for m in c.per_rank)==tuple(m.digest for m in e.per_rank)
        if held is not None:
            assert np.array_equal(c.best_rank.predict(held),e.best_rank.predict(held))
            assert np.array_equal(c.one_se_rank.predict(held),e.one_se_rank.predict(held))
    result=dict(n=len(g),groups=len(set(g)),source_width=X.shape[1],target_width=Y.shape[1],
        ranks=ranks,repeat=repeat,exact_scores_maps=True,rank=c.best_rank.requested_rank,
        compact_rank=c.one_se_rank.requested_rank,fraction=c.best_rank.fraction,
        map_digest=c.best_rank.digest,compact_digest=c.one_se_rank.digest,
        csa09_ms=median(timings["csa09"]),grouped_ms=median(timings["grouped"]),
        direct_ms=median(timings["direct"]),csa09_fallback=a.fallback_reason,
        fallback=b.fallback_reason,stats_groups=b.group_stats,gram_eigensystems=b.gram_eigensystems,
        private_positive_svds=b.private_positive_svds,private_zero_folds=b.private_zero_folds,
        exact_rescore_folds=b.exact_rescore_folds,exact_rescore_fractions=b.exact_rescore_fractions,
        max_selected_score_delta=b.max_selected_score_delta,logical_workspace=b.logical_workspace_bytes,
        max_workspace=max_workspace_bytes)
    result["speedup"]=result["csa09_ms"]/result["grouped_ms"]
    if scope_digest is not None:
        def receipt(r):
            payload=(scope_digest,tuple(map(int,g)),r.fit_group_scores,
                     tuple(m.digest for m in r.per_rank),r.best_rank.digest,r.one_se_rank.digest)
            return sha256(json.dumps(payload,separators=(",",":")).encode()).hexdigest()
        assert receipt(c)==receipt(e)
        result["fixture_scope_receipt"]=receipt(c)
    return result

def summarize(rows):
    out=[]
    for dataset,case in sorted({(r["dataset"],r["case"])for r in rows}):
        rr=[r for r in rows if r["dataset"]==dataset and r["case"]==case]
        out.append(dict(dataset=dataset,case=case,panels=len(rr),exact_comparisons=sum(r["repeat"]for r in rr),
            csa09_median_ms=median(r["csa09_ms"]for r in rr),grouped_median_ms=median(r["grouped_ms"]for r in rr),
            direct_median_ms=median(r["direct_ms"]for r in rr),median_speedup=median(r["speedup"]for r in rr),
            total_speedup=sum(r["csa09_ms"]for r in rr)/sum(r["grouped_ms"]for r in rr),
            setup_median_ms=median(r["setup_ms"]for r in rr),
            including_setup_median_speedup=median((r["csa09_ms"]+r["setup_ms"])/(r["grouped_ms"]+r["setup_ms"])for r in rr),
            grouped_win_panels=sum(r["speedup"]>1 for r in rr),hkb_calls=sum(r["hkb_calls"]for r in rr),
            fallback_count=sum(r["fallback"]is not None for r in rr),
            max_workspace=max(r["logical_workspace"]for r in rr),
            max_selected_score_delta=max(r["max_selected_score_delta"]for r in rr)))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True)
    p.add_argument("--descriptors",type=Path,required=True);p.add_argument("--large",action="store_true")
    a=p.parse_args();doc=json.loads(a.descriptors.read_bytes());rows=[]
    # Reuse exact declared source panels, substituting only numerical
    # timing function. The benchmark reads no extra HKB/physical facts.
    sources.compare=compare
    datasets=(("hapt",lambda:sources.hapt(a.hapt)),("wisdm",lambda:sources.wisdm(doc)),
              ("hkb",sources.hkb))
    if a.large:datasets=(*datasets,("large",lambda:sources.large(128<<20)))
    for label,fun in datasets:
        rows.extend(fun());print(label+" complete",file=__import__("sys").stderr,flush=True)
    print(json.dumps(dict(version="goa.grouped-rank-fast.v1",rows=rows,summary=summarize(rows),
       hapt_sha=sources.HAPT_SHA,wisdm_descriptor_sha=sha256(json.dumps(doc,sort_keys=True,allow_nan=False).encode()).hexdigest()),
       sort_keys=True,indent=2,allow_nan=False))

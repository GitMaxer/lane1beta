"""Exact complement upper pruning vs strict observed witness planner.

Same actual CSA19 real WISDM FIT geometries, compare full exact plans,
conditioning, coordinate budgets and post-commit held audit outcomes.
No source current read shortcuts. Additional synthetic wider workloads
and actual typed HKB test-only planner substitution.
"""
from __future__ import annotations

import argparse,json
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
import numpy as np
from .prepare_chain_shards import file_hash,DESCRIPTOR_SHA
from .benchmark_wisdm_chain_complement import prepare_predictions
from .benchmark_wisdm_observed_span import batch_projection,BUDGETS
from .observed_span import witness_span_frontier_comparison,_exact_coeff
from .observed_span_fast import witness_span_frontier_fast,complement_probe
from .test_observed_span_fast import same_plan
from .test_observed_span import fixture
from .observed_intermediate_hkb import read_observed_rows,project_with_current_rows

def compare(R,W,blocks,budgets,*,meta,reverse=False):
    if reverse:
        t0=perf_counter();f=witness_span_frontier_fast(R,W,blocks,budgets);fast=1000*(perf_counter()-t0)
        t0=perf_counter();raw,cond=witness_span_frontier_comparison(R,W,blocks,budgets);strict=1000*(perf_counter()-t0)
    else:
        t0=perf_counter();raw,cond=witness_span_frontier_comparison(R,W,blocks,budgets);strict=1000*(perf_counter()-t0)
        t0=perf_counter();f=witness_span_frontier_fast(R,W,blocks,budgets);fast=1000*(perf_counter()-t0)
    assert all(same_plan(a,b)for a,b in zip((*raw,*cond),(*f.lexicographic,*f.conditioned),strict=True))
    row=dict(**meta,source_width=W.shape[0],known_rank=len(R),downstream_width=W.shape[1],blocks=len(blocks),
        strict_ms=strict,fast_ms=fast,speedup=strict/fast,exact_plan_parity=True,
        strict_subset_solves=raw[0].candidates_evaluated,fast_probes=f.private_probes,fast_strict_solves=f.strict_solves,
        pruned=f.pruned,guarded_probes=f.guarded_probes,guarded_strict_solves=f.guarded_strict_solves,
        max_private_probe_workspace=f.max_private_probe_workspace,max_strict_workspace=f.max_strict_workspace,
        fallback=f.fallback_reason,plans=[dict(budget=p.budget,rank=p.exact_rank,cost=len(p.coordinate_indices),
            coordinate_indices=p.coordinate_indices,inferred_sensitivity=p.inferred_sensitivity,
            observed_sensitivity=p.observed_sensitivity)for p in cond])
    return row,(raw,cond),(f.lexicographic,f.conditioned)

def audit_all(R,W,blocks):
    total=over=guarded=0;worst_gap=0
    for n in range(len(blocks)+1):
        for ids in combinations(range(len(blocks)),n):
            coords=tuple(sorted(j for i in ids for j in blocks[i]))
            probe=complement_probe(R,W,coords);N,*_=_exact_coeff(R,W,coords)
            assert probe.upper_rank>=N.shape[1]
            gap=probe.upper_rank-N.shape[1]
            total+=1;over+=gap>0;guarded+=probe.guard_reason is not None;worst_gap=max(worst_gap,gap)
    return dict(subsets=total,conservative_overestimates=over,guarded=guarded,max_overestimate=worst_gap,underestimates=0)

def wisdm(shards):
    manifest=json.loads((shards/"manifest.json").read_bytes())
    if manifest["version"]!="goa.wisdm-chain-shards.v1"or manifest["descriptor_sha"]!=DESCRIPTOR_SHA:raise ValueError("pinned manifest")
    rows=[];audits=[]
    for meta in manifest["cases"]:
        pp=shards/meta["public"]
        if file_hash(pp)!=meta["public_sha"]:raise ValueError("public shard SHA")
        with np.load(pp,allow_pickle=False)as z:public={k:z[k]for k in z.files}
        arms,commitment=prepare_predictions(public,meta);held_pending=[]
        commit=sha256(commitment.encode())
        for rank,h1,h2,budget,geoms,preds,direct,direct_pred,geo_ms,pred_ms,direct_pred_ms in arms:
            for name,g in geoms.items():
                W=(h1.ys/h2.xs)[:,None]*(h2.model.P@g.V2);R=g.R1
                if W.shape[1]==0:continue
                for mode,Q in (("conditional",R),("observed_only",np.zeros((0,R.shape[1])))):
                    for kind,blocks in (("axis",tuple((i,)for i in range(len(h1.ys)))),
                                        ("pair",tuple((i,i+1)for i in range(0,len(h1.ys),2)))):
                        row,slow,fast=compare(Q,W,blocks,BUDGETS,reverse=len(rows)%2==1,
                            meta=dict(dataset="wisdm",seed=meta["seed"],device=meta["source"],rank=rank,
                                      chain_arm=name,mode=mode,block_policy=kind))
                        rows.append(row)
                        # All exact coordinate plans/coefficients fixed
                        # before audit read. Compare actual held outcomes
                        # on every distinct plan (skip identical budgets).
                        for p in slow[1]:
                            commit.update(str((rank,name,mode,kind,p.budget,p.coordinate_indices)).encode())
                            commit.update(p.exact_coefficients.tobytes())
                        held_pending.append((row,Q,W,h1,h2,g,preds[name],slow,fast,mode))
                        # Exhaustively audit every private upper on a
                        # predeclared first-split phone subset.
                        if meta["seed"]==9051 and meta["source"]=="phone":
                            audits.append(dict(seed=meta["seed"],device=meta["source"],rank=rank,chain_arm=name,mode=mode,
                                               block_policy=kind,**audit_all(Q,W,blocks)))
        committed=commit.hexdigest()
        ap=shards/meta["audit"]
        if file_hash(ap)!=meta["audit_sha"]:raise ValueError("audit shard SHA")
        with np.load(ap,allow_pickle=False)as z:audit={k:z[k]for k in z.files}
        for p in ("id","g","act"):assert np.array_equal(public["held_"+p],audit["held_"+p])
        for row,Q,W,h1,h2,g,pred,slow,fast,mode in held_pending:
            actual=(audit["held_mid"]-h1.ym)/h1.ys;u=pred["known_intermediate"]if mode=="conditional"else np.zeros((len(actual),0))
            offset=((h1.ym-h2.xm)/h2.xs)@h2.model.P@g.V2
            count=conflict=0;unique=set()
            for a,b in zip(slow[1],fast[1]):
                key=(a.coordinate_indices,a.exact_coefficients.tobytes())
                if key in unique:continue
                unique.add(key)
                left=batch_projection(Q,W,h1.model.origin,u,actual,a,offset)
                right=batch_projection(Q,W,h1.model.origin,u,actual,b,offset)
                assert all(np.array_equal(x,y)for x,y in zip(left,right,strict=True))
                count+=len(left[0]);conflict+=int(np.sum(~left[0]))if a.exact_rank else 0
            row.update(held_qualification_rows=count,held_conflict_rows=conflict,exact_held_qualification=True,source_plan_commitment=committed)
        print(f'{meta["seed"]} {meta["source"]} exact plans and audit',file=__import__("sys").stderr,flush=True)
    return rows,audits

def synthetic():
    rows=[];audits=[]
    for seed in (619,631):
        for d,r,k,n in ((32,4,4,12),(64,8,8,10),(128,8,16,8)):
            rng=np.random.default_rng(seed+d);R=np.linalg.qr(rng.normal(size=(d,r)))[0].T;W=rng.normal(size=(d,k))
            blocks=tuple(tuple(map(int,x))for x in np.array_split(np.arange(d),n))
            budgets=(0,d//4,d//2,3*d//4,d)
            row,_,_=compare(R,W,blocks,budgets,meta=dict(dataset="synthetic",seed=seed,case="wide"),
                            reverse=len(rows)%2==1);rows.append(row)
        # Tiny restricted singulars and near-null residuals, plus exact
        # dependent W columns, no privilege to promote approximate rank.
        d=8;R=np.eye(d)[:2].copy();R[0,0]=1.;R[0,4]=1e-13;R[0]/=np.linalg.norm(R[0])
        W=np.zeros((d,3));W[0,0]=1.;W[4,0]=1e-15;W[5,1]=1e-12;W[:,2]=W[:,1]
        blocks=tuple((i,)for i in range(d));budgets=(0,2,4,6,8)
        row,_,_=compare(R,W,blocks,budgets,meta=dict(dataset="synthetic",seed=seed,case="near_boundary"),
                        reverse=len(rows)%2==1);rows.append(row)
        audits.append(dict(dataset="synthetic",seed=seed,case="near_boundary",**audit_all(R,W,blocks)))
    return rows,audits

def hkb():
    rows=[]
    def fast(R,W,blocks,budgets):
        f=witness_span_frontier_fast(R,W,blocks,budgets);return f.lexicographic,f.conditioned
    for seed in (619,631,643,659):
        for d,k in ((8,2),(12,4)):
            b,kw,req,full,x,data=fixture(seed,d);bundle=read_observed_rows(b,requests=req,**kw).bundle
            rng=np.random.default_rng(seed+d);R=np.linalg.qr(rng.normal(size=(d,k)))[0].T;W=rng.normal(size=(d,k));u=x@R.T
            before=b.dumps();timings={"strict":[],"fast":[]}
            for repeat in range(2):
                order=("strict","fast")if repeat==0 else ("fast","strict")
                for name in order:
                    t0=perf_counter()
                    if name=="strict":a=project_with_current_rows(b,bundle,R,W,np.zeros(d),u,budget=d)
                    else:
                        with patch("experiments.knowledge_core_unification.goa_orange.observed_intermediate_hkb.witness_span_frontier_comparison",side_effect=fast):
                            c=project_with_current_rows(b,bundle,R,W,np.zeros(d),u,budget=d)
                    timings[name].append(1000*(perf_counter()-t0))
                assert a.status==c.status and a.projection==c.projection and same_plan(a.plan,c.plan)
                assert a.pins==c.pins and a.observed_bundle_digest==c.observed_bundle_digest
                assert a.hkb_calls==c.hkb_calls and a.frame_bytes==c.frame_bytes and b.dumps()==before
            rows.append(dict(dataset="hkb",seed=seed,source_width=d,downstream_width=k,exact_qualification=True,
                             strict_ms=median(timings["strict"]),fast_ms=median(timings["fast"]),hkb_calls=a.hkb_calls,
                             frame_bytes=a.frame_bytes,status=a.status))
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shards",type=Path,required=True);a=p.parse_args()
    rows,audits=wisdm(a.shards);r,au=synthetic();rows+=r;audits+=au
    actual=hkb()
    print(json.dumps(dict(version="goa.observed-span-fast.v1",rows=rows,upper_audits=audits,
        actual_hkb_qualification=actual,descriptor_sha=DESCRIPTOR_SHA),sort_keys=True,indent=2,allow_nan=False))

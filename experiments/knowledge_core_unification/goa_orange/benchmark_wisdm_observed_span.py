"""Actual held WISDM audit of explicit additional intermediate rows.

Uses CSA18 independent source shards and source-prediction commitment;
coordinates/paired blocks chosen from FIT geometry before opening audit.
Additional observed values come only from the actual withheld intermediate
descriptor. Hypothetical arbitrary leakage-row sensor is a mathematical
lower-bound comparator, not an actual HKB API. No new facts or full fill.
"""
from __future__ import annotations

import argparse,json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from .prepare_chain_shards import file_hash,DESCRIPTOR_SHA
from .benchmark_wisdm_chain_complement import prepare_predictions,_rms
from .observed_span import witness_span_frontier_comparison,prefix_witness_span,hypothetical_scalar_lower_bound,project_observed_span

BUDGETS=(0,2,4,6,8,10,12)

def prepare_plans(arms,source_commitment):
    out={};commit=sha256(source_commitment.encode())
    for rank,h1,h2,budget,geoms,preds,direct,direct_pred,geo_ms,pred_ms,direct_pred_ms in arms:
        for name,g in geoms.items():
            W=(h1.ys/h2.xs)[:,None]*(h2.model.P@g.V2);R=g.R1
            if W.shape[1]==0:continue
            axis=tuple((i,)for i in range(len(h1.ys)));pair=tuple((i,i+1)for i in range(0,len(h1.ys),2))
            t0=perf_counter();plans={}
            for mode,Q in (("conditional",R),("observed_only",np.zeros((0,R.shape[1])))):
                for label,blocks in (("axis",axis),("pair",pair)):
                    plain,conditioned=witness_span_frontier_comparison(Q,W,blocks,BUDGETS)
                    plans[mode,label]=plain;plans[mode,"conditioned_"+label]=conditioned
                plans[mode,"prefix_pair"]=tuple(prefix_witness_span(Q,W,pair,budget=b)for b in BUDGETS)
            plan_ms=1000*(perf_counter()-t0)
            lower,hyp=hypothetical_scalar_lower_bound(R,W)
            for k,frontier in sorted(plans.items()):
                commit.update(str((rank,name,k)).encode())
                for p in frontier:
                    commit.update(str((p.budget,p.coordinate_indices,p.exact_rank)).encode())
                    commit.update(p.exact_coefficients.tobytes())
            out[rank,name]=(W,R,plans,lower,hyp,plan_ms)
    return out,commit.hexdigest()

def batch_projection(R,W,origin,known,actual,plan,offset):
    n=len(actual)
    if not plan.exact_rank:return np.zeros(n,bool),np.zeros((n,0)),np.zeros(n)
    ids=plan.coordinate_indices;B=np.eye(R.shape[1])[list(ids)]
    base=known@R+origin;M=B@(np.eye(R.shape[1])-R.T@R)
    measured=actual[:,list(ids)]-base[:,list(ids)]
    if len(ids):
        delta=np.linalg.lstsq(M,measured.T,rcond=128*np.finfo(float).eps*max(M.shape))[0].T
        consistency=np.linalg.norm(delta@M.T-measured,axis=1)
    else:delta=np.zeros_like(base);consistency=np.zeros(n)
    guard=128*np.finfo(float).eps*max(1,R.shape[1],len(ids))*np.maximum.reduce(
        (np.ones(n),np.linalg.norm(actual[:,list(ids)],axis=1),np.linalg.norm(base,axis=1)))
    ok=(consistency<=guard)&(np.linalg.norm(delta@R.T,axis=1)<=guard*np.maximum(1.,np.linalg.norm(delta,axis=1)))
    pred=(base@W+delta@W+offset)@plan.exact_coefficients
    # Compare scalar production-style numerical contract exactly for one
    # actual caller-supplied row (no hidden intermediate filling).
    single=project_observed_span(R,W,origin,known[0],ids,actual[0,list(ids)],plan,offset=offset)
    if ok[0]:
        assert single.status=="conditional_exact_candidate_only"
        np.testing.assert_allclose(single.exact_coordinates,pred[0],atol=1e-10,rtol=0.)
    else:assert single.status=="observed_candidate_conflict"
    return ok,pred,consistency

def evaluate(public,audit,meta,arms,plans,commit):
    for k in ("id","g","act"):
        if not np.array_equal(public["held_"+k],audit["held_"+k]):raise ValueError("held audit identity mismatch")
    rows=[];geom=[]
    for rank,h1,h2,budget,geoms,preds,direct,direct_pred,geo_ms,pred_ms,direct_pred_ms in arms:
        for name,g in geoms.items():
            if (rank,name)not in plans:continue
            W,R,frontiers,lower,hyp,plan_ms=plans[rank,name]
            mid=(audit["held_mid"]-h1.ym)/h1.ys
            target=(audit["held_y"]-h2.ym)/h2.ys
            actual_z=((audit["held_mid"]-h2.xm)/h2.xs)@h2.model.P@g.V2
            measured_target=(target-h2.model.origin)@g.R2.T
            offset=((h1.ym-h2.xm)/h2.xs)@h2.model.P@g.V2
            u=preds[name]["known_intermediate"];base=u@R+h1.model.origin
            # Hypothetical lower-bound arbitrary linear observation.
            # Actual audit permits computing these values *counterfactually*;
            # there is no HKB/projection sensor receipt for them.
            hypothetical_delta=((mid-base)@hyp.T)@hyp
            hz=(base+hypothetical_delta)@W+offset
            oracle_error=_rms(actual_z-measured_target)
            hyp_error=_rms(hz-actual_z)
            common=dict(seed=meta["seed"],device=meta["source"],rank=rank,chain_arm=name,
                        hop1_known_rank=len(R),downstream_rank=W.shape[1],plan_commitment=commit,execution_permitted=False)
            mincost={}
            for key,front in frontiers.items():
                valid=[p for p in front if p.exact_rank==W.shape[1]]
                mincost[":".join(key)]=None if not valid else min(len(p.coordinate_indices)for p in valid)
            geom.append(dict(**common,hypothetical_scalar_lower=lower,min_full_cost=mincost,
                plan_ms=plan_ms,held_rows=len(mid),full_observed_oracle_target_rms=float(np.mean(oracle_error)),
                hypothetical_conditional_vs_full_rms=float(np.mean(hyp_error)),
                hypothetical_is_actual_api=False,full_observed_coordinate_cost=R.shape[1]))
            for (mode,label),front in frontiers.items():
                source=R if mode=="conditional"else np.zeros((0,R.shape[1]))
                known=u if mode=="conditional"else np.zeros((len(u),0))
                for p in front:
                    ok,z,conf=batch_projection(source,W,h1.model.origin,known,mid,p,offset)
                    for scope,mask in (("known",np.isin(public["held_act"],meta["known_activities"])),
                                        ("held_activity",~np.isin(public["held_act"],meta["known_activities"]))):
                        selected=mask&ok
                        if p.exact_rank:
                            oracle=actual_z@p.exact_coefficients;truth=measured_target@p.exact_coefficients
                            e=_rms(z-oracle);te=_rms(z-truth)
                            error=float(np.mean(e[selected]))if selected.any()else None
                            target_error=float(np.mean(te[selected]))if selected.any()else None
                        else:error=target_error=None
                        rows.append(dict(**common,mode=mode,block_policy=label,budget=p.budget,scope=scope,
                            used_coordinates=p.coordinate_indices,cost=len(p.coordinate_indices),exact_rank=p.exact_rank,
                            unknown_downstream_rank=p.unknown_downstream_rank,held_rows=int(mask.sum()),
                            conditional_rows=int(selected.sum()),conflict_rows=int(np.sum(mask&~ok))if p.exact_rank else 0,
                            numeric_vs_full_read_rms=error,numeric_target_rms=target_error,
                            max_consistency_residual=float(np.max(conf[mask]))if mask.any()else 0.,
                            hypothetical_scalar_lower=lower,candidates=p.candidates_evaluated,
                            inferred_sensitivity=p.inferred_sensitivity,observed_sensitivity=p.observed_sensitivity))
    return rows,geom

def summarize(rows,geoms):
    out=[]
    keys=sorted({(r["rank"],r["chain_arm"],r["mode"],r["block_policy"],r["budget"])for r in rows})
    for k in keys:
        rr=[r for r in rows if (r["rank"],r["chain_arm"],r["mode"],r["block_policy"],r["budget"])==k]
        served=sum(r["conditional_rows"]for r in rr)
        out.append(dict(rank=k[0],chain_arm=k[1],mode=k[2],block_policy=k[3],budget=k[4],
            panel_contexts=len(rr),full_rank_panels=sum(r["exact_rank"]==r["downstream_rank"]for r in rr),
            mean_exact_rank=float(np.mean([r["exact_rank"]for r in rr])),
            mean_cost=float(np.mean([r["cost"]for r in rr])),held_rows=sum(r["held_rows"]for r in rr),
            conditional_rows=served,conflict_rows=sum(r["conflict_rows"]for r in rr),
            numeric_vs_full_read_rms=None if not served else sum(r["numeric_vs_full_read_rms"]*r["conditional_rows"]for r in rr if r["conditional_rows"])/served))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shards",type=Path,required=True);a=p.parse_args()
    manifest=json.loads((a.shards/"manifest.json").read_bytes())
    if manifest["version"]!="goa.wisdm-chain-shards.v1"or manifest["descriptor_sha"]!=DESCRIPTOR_SHA:raise ValueError("pinned manifest")
    rows=[];geoms=[]
    for meta in manifest["cases"]:
        pp=a.shards/meta["public"]
        if file_hash(pp)!=meta["public_sha"]:raise ValueError("public shard SHA")
        with np.load(pp,allow_pickle=False)as z:public={k:z[k]for k in z.files}
        arms,source_commit=prepare_predictions(public,meta)
        plans,commit=prepare_plans(arms,source_commit)
        # Both coordinate subset plans and source-only predictions fixed
        # before ANY audit file hash/open. No value-based subset selection.
        ap=a.shards/meta["audit"]
        if file_hash(ap)!=meta["audit_sha"]:raise ValueError("audit shard SHA")
        with np.load(ap,allow_pickle=False)as z:audit={k:z[k]for k in z.files}
        rr,gg=evaluate(public,audit,meta,arms,plans,commit);rows.extend(rr);geoms.extend(gg)
        print(f'{meta["seed"]} {meta["source"]} span plans committed then audited',file=__import__("sys").stderr,flush=True)
    print(json.dumps(dict(version="goa.wisdm-observed-span.v1",descriptor_sha=manifest["descriptor_sha"],
        source_shard_manifest=manifest,geometry=geoms,rows=rows,summary=summarize(rows,geoms)),
        sort_keys=True,indent=2,allow_nan=False))

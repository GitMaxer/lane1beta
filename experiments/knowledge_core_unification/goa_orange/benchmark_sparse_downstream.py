"""Actual observed downstream sparse block map, independent HELD transfer.

Only explicit selected intermediate coordinates are passed to sparse
predictor, not missing-coordinate fills. Target-complement mean fill
is diagnostic only. Held target audit physically separate and opened
after every source prediction commitment. Strong dense/mean/fixed
controls, equal FIT/CAL rows and exact persistent numeric budgets.
"""
from __future__ import annotations

import argparse,json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from .prepare_chain_shards import file_hash,DESCRIPTOR_SHA
from .sparse_observed_map import fit_sparse_family,choose_sparse_control,dense_budget_control
from .benchmark_wisdm_interspace import weights

BLOCKS=tuple((i,i+1)for i in range(0,12,2))
CONFIGS=((1,2),(2,2),(3,2),(2,4),(3,4))
METHODS=("best","prefix","variance","correlation","random")

def prepare(public,meta,*,family_builder=None):
    if "held_y"in public:raise ValueError("held target not allowed")
    X,Y,g=(public["fit2_"+k]for k in ("x","y","g"))
    if set(g)!=set(meta["fit"])or set(public["cal2_g"])!=set(meta["cal"])or set(public["held_g"])!=set(meta["held"]):
        raise ValueError("explicit participant groups")
    if set(g)&(set(meta["cal"])|set(meta["held"]))or set(meta["cal"])&set(meta["held"]):
        raise ValueError("independent actor split")
    t0=perf_counter();f=fit_sparse_family(X,Y,g,BLOCKS,sizes=(1,2,3),ranks=(1,2,3,4,6))if family_builder is None else family_builder(X,Y,g)
    fit_ms=1000*(perf_counter()-t0);hx=public["held_x"];cx=public["cal2_x"]
    # Families of subset/rank/λ CV scores are exact selected FIT-only
    # artifacts; model build cache is local numeric arithmetic only.
    arms=[];digest=sha256(json.dumps(tuple(public["held_id"]),separators=(",",":")).encode())
    dense={}
    for rank in (1,2,3,4,6):
        dense[rank]=choose_sparse_control(f,len(BLOCKS),rank,method="best")
    for n,r in CONFIGS:
        models={m:choose_sparse_control(f,n,r,method=m,seed=meta["seed"])for m in METHODS}
        budget=models["best"].map_bytes
        models["dense_same_rank"]=dense[r]
        match=[m for m in dense.values()if m.map_bytes<=budget]
        if match:models["dense_budget"]=min(match,key=lambda m:(m.fit_score.loss,m.map_bytes))
        info=[]
        for name,m in models.items():
            idx=list(m.selected_coordinates)
            # Exact source read subset in this numerical experiment:
            # no full x passed into the sparse project method.
            ho=m.overlap(m.selected_coordinates,hx[:,idx]);co=m.overlap(m.selected_coordinates,cx[:,idx])
            hd=m.diagnostic_full(m.selected_coordinates,hx[:,idx]);cd=m.diagnostic_full(m.selected_coordinates,cx[:,idx])
            info.append(dict(name=name,map=m,held_overlap=ho,cal_overlap=co,held_diag=hd,cal_diag=cd,
                             map_bytes=m.map_bytes,source_coordinates=len(idx),same_budget=m.map_bytes<=budget))
        # Exact same target row-space as the selected sparse candidate:
        # mean requires no source read and cannot exploit a broader
        # low-variance full-dimensional error metric.
        best=models["best"];mu_z=(-best.model.origin)@best.model.Q.T
        ho=np.broadcast_to(mu_z,(len(hx),len(mu_z)));co=np.broadcast_to(mu_z,(len(cx),len(mu_z)))
        hd=(ho@best.model.Q+best.model.origin)*best.target_scale+best.target_mean
        cd=(co@best.model.Q+best.model.origin)*best.target_scale+best.target_mean
        mem=best.model.Q.nbytes+best.model.origin.nbytes+best.target_mean.nbytes+best.target_scale.nbytes
        info.append(dict(name="mean_sparse_basis",map=best,held_overlap=ho,cal_overlap=co,held_diag=hd,cal_diag=cd,
                         map_bytes=mem,source_coordinates=0,same_budget=mem<=budget))
        # Strong full ridge and mean numeric baselines: no target rank
        # certificate, ordinary full output numeric candidates.
        for name in ("dense_full","mean","dense_budget_mean") if not match else ("dense_full","mean"):
            if name=="dense_full":
                fn=lambda z:(((z-f.source_mean)/f.source_scale)@f.full_matrix+f.full_origin)*f.target_scale+f.target_mean
                cost=f.full_matrix.nbytes+f.full_origin.nbytes+sum(a.nbytes for a in(f.source_mean,f.source_scale,f.target_mean,f.target_scale));read=12
            else:
                fn=lambda z:np.broadcast_to(f.target_mean,(len(z),len(f.target_mean)));cost=f.target_mean.nbytes;read=0
            info.append(dict(name=name,map=None,held_overlap=None,cal_overlap=None,held_diag=fn(hx),cal_diag=fn(cx),
                             map_bytes=cost,source_coordinates=read,same_budget=cost<=budget))
        for a in info:
            digest.update(str((n,r,a["name"])).encode())
            if a["map"]is not None:digest.update(a["map"].digest.encode())
            for key in ("held_overlap","held_diag"):
                if a[key]is not None:digest.update(str(a[key].shape).encode());digest.update(np.asarray(a[key],dtype="<f8").tobytes())
        arms.append((n,r,budget,info))
    return f,arms,digest.hexdigest(),fit_ms

def _rms(a):return np.sqrt(np.mean(a*a,axis=-1))

def evaluate(public,audit,meta,f,arms,commit,fit_ms):
    for k in ("id","g","act"):
        if not np.array_equal(public["held_"+k],audit["held_"+k]):raise ValueError("held identity mismatch")
    cy=(public["cal2_y"]-f.target_mean)/f.target_scale;hy=(audit["held_y"]-f.target_mean)/f.target_scale
    rows=[]
    for n,r,budget,info in arms:
        for a in info:
            m=a["map"]
            if m is None:
                ce=_rms((a["cal_diag"]-public["cal2_y"])/f.target_scale)
                he=_rms((a["held_diag"]-audit["held_y"])/f.target_scale)
                q=np.eye(cy.shape[1]);out_rank=len(q);unknown=0
            else:
                q=m.model.Q;out_rank=m.model.effective_rank;unknown=m.model.unknown_target_rank
                cm,_=m.model.target_parts(cy);hm,_=m.model.target_parts(hy)
                ce=_rms(a["cal_overlap"]-cm)if out_rank else np.full(len(cy),np.inf)
                he=_rms(a["held_overlap"]-hm)if out_rank else np.full(len(hy),np.inf)
            diag_error=_rms((a["held_diag"]-audit["held_y"])/f.target_scale)
            for activity in sorted(set(public["held_act"])):
                c=public["cal2_act"]==activity;h=public["held_act"]==activity
                wc=weights(public["cal2_g"][c])if c.any()else np.zeros(0);wh=weights(public["held_g"][h])
                # Common FIT-normalized target residual mean zero. Coverage
                # of observed target variation in represented rowspace.
                total=float(wc@np.sum(cy[c]**2,axis=1));known=float(wc@np.sum((cy[c]@q.T)**2,axis=1))
                coverage=known/total if total>1e-14 else 0.
                totalh=float(wh@np.sum(hy[h]**2,axis=1));knownh=float(wh@np.sum((hy[h]@q.T)**2,axis=1))
                hcoverage=knownh/totalh if totalh>1e-14 else 0.
                baseline=float(wc@np.mean((cy[c]@q.T)**2,axis=1))if out_rank else 0.
                gain=1.-float(wc@(ce[c]**2))/baseline if baseline>1e-14 else -1.
                if len(set(public["cal2_g"][c]))<3:status="insufficient_independent_cal"
                elif out_rank==0:status="rank_zero_no_overlap"
                elif coverage<.20:status="insufficient_cal_coverage"
                elif np.max(ce[c])>1.5:status="cal_refused_no_retry"
                elif a["name"]not in ("mean","dense_budget_mean","mean_sparse_basis")and not a["name"].startswith("mean_basis_")and gain<.05:status="no_cal_gain_over_mean"
                else:status="numeric_candidate_only"
                served=int(h.sum())if status=="numeric_candidate_only"else 0
                rows.append(dict(seed=meta["seed"],device=meta["source"],activity=str(activity),
                    scope="known"if activity in meta["known_activities"]else "held_activity",
                    blocks=n,rank=r,arm=a["name"],status=status,source_coordinates=a["source_coordinates"],
                    selected_blocks=None if m is None or a["source_coordinates"]==0 else m.selected_blocks,selected_coordinates=None if m is None or a["source_coordinates"]==0 else m.selected_coordinates,
                    actual_rank=out_rank,unknown_target_rank=unknown,map_bytes=a["map_bytes"],sparse_budget=budget,
                    same_budget=a["same_budget"],fit_rows=len(public["fit2_g"]),fit_groups=len(set(public["fit2_g"])),
                    cal_rows=int(c.sum()),held_rows=int(h.sum()),fit_family_ms=fit_ms,
                    fit_score=None if m is None or a["source_coordinates"]==0 else m.fit_score.loss,fit_fraction=None if a["source_coordinates"]==0 else (f.full_fraction if m is None else m.fit_score.fraction),
                    source_prediction_commitment=commit,cal_max=None if not c.any()or not np.isfinite(ce[c]).all()else float(np.max(ce[c])),
                    cal_coverage=coverage,cal_gain=gain,served=served,correct=int(np.sum(he[h]<=1.5))if served else 0,
                    held_projected_rms=None if not np.isfinite(he[h]).all()else float(wh@he[h]),
                    held_coverage=hcoverage,diagnostic_full_rms=float(wh@diag_error[h]),execution_permitted=False))
    return rows

def summarize(rows):
    out=[]
    key=lambda r:(r["device"],r["scope"],r["blocks"],r["rank"],r["arm"])
    for k in sorted(set(map(key,rows))):
        rr=[r for r in rows if key(r)==k]
        def avg(name):
            a=[r for r in rr if r.get(name)is not None]
            return None if not a else sum(r[name]*r["held_rows"]for r in a)/sum(r["held_rows"]for r in a)
        out.append(dict(device=k[0],scope=k[1],blocks=k[2],rank=k[3],arm=k[4],panels=len(rr),
                        total=sum(r["held_rows"]for r in rr),served=sum(r["served"]for r in rr),
                        correct=sum(r["correct"]for r in rr),map_bytes=avg("map_bytes"),
                        source_coordinates=avg("source_coordinates"),actual_rank=avg("actual_rank"),
                        projected_rms=avg("held_projected_rms"),diagnostic_full_rms=avg("diagnostic_full_rms"),
                        held_coverage=avg("held_coverage"),same_budget_panels=sum(r["same_budget"]for r in rr)))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shards",type=Path,required=True);a=p.parse_args()
    manifest=json.loads((a.shards/"manifest.json").read_bytes())
    if manifest["version"]!="goa.sparse-downstream-shards.v1"or manifest["descriptor_sha"]!=DESCRIPTOR_SHA:raise ValueError("pinned manifest")
    rows=[];families=[]
    for meta in manifest["cases"]:
        pp=a.shards/meta["public"]
        if file_hash(pp)!=meta["public_sha"]:raise ValueError("source shard SHA")
        with np.load(pp,allow_pickle=False)as z:public={k:z[k]for k in z.files}
        f,arms,commit,ms=prepare(public,meta)
        # Exact selected sparse source predictions committed before audit.
        ap=a.shards/meta["audit"]
        if file_hash(ap)!=meta["audit_sha"]:raise ValueError("held target audit SHA")
        with np.load(ap,allow_pickle=False)as z:audit={k:z[k]for k in z.files}
        rows.extend(evaluate(public,audit,meta,f,arms,commit,ms))
        families.append(dict(seed=meta["seed"],device=meta["source"],fit_family_ms=ms,fit_scores=len(f.scores),
            fold_groups=len(set(f.groups)),variance_order=f.variance_order,correlation_order=f.correlation_order,
            source_prediction_commitment=commit,all_scores=[dict(blocks=s.blocks,coordinates=s.coordinates,rank=s.requested_rank,
                          fraction=s.fraction,loss=s.loss,loss_se=s.loss_se)for s in f.scores.values()]))
        print(f'{meta["seed"]} {meta["source"]} sparse predictions committed then audited',file=__import__("sys").stderr,flush=True)
    print(json.dumps(dict(version="goa.sparse-downstream.v1",descriptor_sha=DESCRIPTOR_SHA,source_shard_manifest=manifest,
        families=families,rows=rows,summary=summarize(rows)),sort_keys=True,indent=2,allow_nan=False))

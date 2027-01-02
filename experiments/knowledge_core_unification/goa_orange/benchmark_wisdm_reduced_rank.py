"""Reduced-rank candidate overlap on the exact CSA-05 WISDM device splits.

FIT group-only rank/regularization selection, identical target descriptors,
CAL and HELD cohorts, matched and shuffled counterpart controls. Full
approximation and unresolved target complement are reported separately.
"""
import argparse,json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from .wisdm_interspace import extract,VERSION,WISDM_SHA
from .benchmark_wisdm_interspace import arrays,weights,moments,fit,shuffle,row_error,SEEDS,THRESHOLDS
from .reduced_rank_interspace import select_rank_family,RankMap


RANKS=(1,2,3,4,6)


def evaluate(name,m,train_ms,scope,activity,X,Y,VX,VY,cal_groups):
    status=not hasattr(m,"status")or m.status=="candidate_only"
    p=m.predict(X);h=row_error(p,Y);v=row_error(m.predict(VX),VY)
    info={}
    for thr in THRESHOLDS:
        qualifying=status and len(set(cal_groups))>=6 and len(v)>0 and float(np.max(v))<=thr
        info[str(thr)]=dict(qualified=bool(qualifying),served=len(h)if qualifying else 0,
            correct=int(np.sum(h<=thr))if qualifying else 0,all_held=len(h),
            diagnostic_correct=int(np.sum(h<=thr)))
    row=dict(model=name,scope=scope,activity=activity,fit_status="candidate_only"if status else m.status,
             map_bytes=m.map_bytes,train_ms=train_ms,held_errors=list(map(float,h)),thresholds=info)
    if isinstance(m,RankMap):
        # Observed target can be decomposed solely for evaluation. In a live
        # prediction the residual orthogonal to Q is unknown, not zero fact.
        z,unknown=m.target_parts(Y)
        zp=X@m.P
        supported=np.sum((zp-z)**2,axis=1)
        unresolved=np.sum(unknown**2,axis=1)
        total=np.sum((p-Y)**2,axis=1)
        np.testing.assert_allclose(supported+unresolved,total,atol=1e-10,rtol=1e-10)
        residual=Y-m.origin
        row.update(rank=m.effective_rank,requested_rank=m.requested_rank,
                   unknown_rank=m.unknown_target_rank,fraction=m.fraction,
                   overlap_squared_error=float(np.sum(supported)),
                   unknown_complement_squared=float(np.sum(unresolved)),
                   actual_target_residual_squared=float(np.sum(residual**2)),
                   decomposition_max_error=float(np.max(np.abs(supported+unresolved-total))))
    return row


def add_family(models,selection,prefix,wall):
    for m in selection.per_rank:
        models[f"{prefix}{m.requested_rank}"]=(m,wall)
    models[f"{prefix}best"]=(selection.best_rank,wall)
    models[f"{prefix}compact"]=(selection.one_se_rank,wall)


def run(doc):
    if doc["version"]!=VERSION or doc["inner_sha"]!=WISDM_SHA:
        raise ValueError("pinned descriptor source")
    user,act,data=arrays(doc)
    rows=[];sizes=[];selects=[]
    users=sorted(set(user));activities=sorted(set(act))
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        u=rng.permutation(users);aid=rng.permutation(activities)
        F,C,H=tuple(map(int,u[:20])),tuple(map(int,u[20:35])),tuple(map(int,u[35:]))
        known,novel=tuple(map(str,aid[:12])),tuple(map(str,aid[12:]))
        fi=np.flatnonzero(np.isin(user,F)&np.isin(act,known))
        ci=np.flatnonzero(np.isin(user,C));hi=np.flatnonzero(np.isin(user,H))
        for src,dst in (("phone","watch"),("watch","phone")):
            X0=data[src,"invariant"].mean(axis=1);Y0=data[dst,"invariant"].mean(axis=1)
            w=weights(user[fi])
            xm,xs=moments(X0[fi],w);ym,ys=moments(Y0[fi],w)
            X=(X0-xm)/xs;Y=(Y0-ym)/ys
            fx,fy,g=X[fi],Y[fi],user[fi]
            models={}
            for n in ("mean","ridge"):
                m=fit(n,fx,fy,g);models["full_"+n]=(m,m.fit_ms)
            shuffled=shuffle(fy,act[fi],seed)
            m=fit("ridge",fx,shuffled,g);models["full_shuffled_ridge"]=(m,m.fit_ms)
            for name,target,kind,frac in (
                ("ridge_rank",fy,"ridge",(0.,.001,.01,.05,.1,.25,.5,1.)),
                ("isometry_rank",fy,"isometry",(0.,)),
                ("shuffled_rank",shuffled,"ridge",(0.,.001,.01,.05,.1,.25,.5,1.))):
                t0=perf_counter()
                s=select_rank_family(fx,target,g,ranks=RANKS,fractions=frac,kind=kind)
                wall=1000*(perf_counter()-t0)
                add_family(models,s,name,wall)
                selects.append(dict(seed=seed,source_device=src,family=name,
                    fit_group_count=s.fit_group_count,fit_rows=len(fx),train_ms=wall,
                    best_rank=s.best_rank.requested_rank,compact_rank=s.one_se_rank.requested_rank,
                    fit_group_scores=s.fit_group_scores))
            # Identical local full-batch predictions, repeat CPU microtiming
            # 20 times per model. The candidate map is already fitted.
            for name,(m,wall) in models.items():
                samples=[]
                for _ in range(20):
                    t0=perf_counter();p=m.predict(X[hi]);samples.append(perf_counter()-t0)
                sizes.append(dict(seed=seed,source_device=src,model=name,n=len(hi),
                    fit_ms=wall,map_bytes=m.map_bytes,prediction_median_us=1e6*median(samples)))
            for activity in activities:
                c=ci[act[ci]==activity];h=hi[act[hi]==activity]
                if not len(h):continue
                scope="known_activity"if activity in known else "held_activity"
                for name,(m,wall)in models.items():
                    r=evaluate(name,m,wall,scope,activity,X[h],Y[h],X[c],Y[c],user[c])
                    rows.append(dict(seed=seed,source_device=src,target_device=dst,**r))
    return dict(version="goa.wisdm-reduced-rank.v1",dataset_sha=WISDM_SHA,
                participants=len(users),paired_activity_groups=len(user),
                rows=rows,selections=selects,timings=sizes,summary=summarize(rows,sizes))


def summarize(rows,times):
    out=[]
    for src in ("phone","watch"):
        for scope in ("known_activity","held_activity"):
            names=sorted({r["model"]for r in rows if r["source_device"]==src and r["scope"]==scope})
            for name in names:
                rr=[r for r in rows if r["source_device"]==src and r["scope"]==scope and r["model"]==name]
                tt=[t for t in times if t["source_device"]==src and t["model"]==name]
                per={}
                for thr in THRESHOLDS:
                    k=str(thr)
                    per[k]=dict(qualified_activity_panels=sum(r["thresholds"][k]["qualified"]for r in rr),
                        served=sum(r["thresholds"][k]["served"]for r in rr),
                        correct=sum(r["thresholds"][k]["correct"]for r in rr),
                        all_held=sum(r["thresholds"][k]["all_held"]for r in rr),
                        diagnostic_correct=sum(r["thresholds"][k]["diagnostic_correct"]for r in rr))
                row=dict(source_device=src,scope=scope,model=name,panels=len(rr),
                        mean_rmse=float(np.mean([x for r in rr for x in r["held_errors"]])),
                        map_bytes_min=min(r["map_bytes"]for r in rr),
                        map_bytes_max=max(r["map_bytes"]for r in rr),
                        median_batch_prediction_us=median(t["prediction_median_us"]for t in tt),
                        median_train_ms=median(t["fit_ms"]for t in tt),thresholds=per)
                if "rank"in rr[0]:
                    denom=sum(r["actual_target_residual_squared"]for r in rr)
                    row.update(rank_min=min(r["rank"]for r in rr),rank_max=max(r["rank"]for r in rr),
                      unknown_rank_min=min(r["unknown_rank"]for r in rr),
                      unknown_rank_max=max(r["unknown_rank"]for r in rr),
                      unknown_target_residual_fraction=sum(r["unknown_complement_squared"]for r in rr)/denom if denom>0 else 0.,
                      decomposition_max_error=max(r["decomposition_max_error"]for r in rr))
                out.append(row)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--wisdm",type=Path);p.add_argument("--descriptors",type=Path)
    a=p.parse_args()
    if bool(a.wisdm)==bool(a.descriptors):raise ValueError("one pinned archive or descriptor cache")
    d=extract(a.wisdm) if a.wisdm else json.loads(a.descriptors.read_bytes())
    raw=json.dumps(d,sort_keys=True,allow_nan=False).encode()
    result=run(d);result["descriptor_sha256"]=sha256(raw).hexdigest()
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))

"""Real participant-held stable-subspace A/B, equal represented rank.

Same FIT/CAL/HELD participant separation as CSA15. Stable rowspace
chosen using FIT leave-group maps only. CAL maximum projected RMS,
measured residual coverage and gain over FIT mean; no HELD tuning.
Equal-rank prefix/axis/mean-projector, direct refit and projected full
ridge controls. Full-vector fill is not returned or scored as knowledge.
"""
from __future__ import annotations

import argparse,json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from .stable_subspace import select_stable_subspace,fixed_subspace,common_support,worst_support,_GUARD
from .chart_influence import fit_influence
from .benchmark_hapt_cross_space import records,xy,fold,path_for,EDGES,SEEDS as HSEEDS,HAPT_SHA
from .benchmark_wisdm_interspace import arrays,weights,grouped_select,SEEDS as WSEEDS
from .wisdm_interspace import VERSION,WISDM_SHA

THRESHOLD=.80

def fold_bases(model):
    out=[]
    for f in model.folds:
        q=f.model.Q*(f.ys/model.base.ys)[None,:]
        if len(q):
            _,s,Vt=np.linalg.svd(q,full_matrices=False);q=Vt[s>1e-12*s[0]]
        out.append(q)
    return tuple(out)

def build(X,Y,g,*,task,rank,reference=None):
    t0=perf_counter();base=fit_influence(X,Y,g,task=task,kind="rank",rank=rank,scale_reference=reference)
    fit_ms=1000*(perf_counter()-t0);q=base.base.model.Q;fold=fold_bases(base)
    if not len(q):return dict(base=base,sub=None,arms={},fit_ms=fit_ms,selection_ms=0.,refit_ms=0.)
    t0=perf_counter();sub=select_stable_subspace(q,fold,threshold=THRESHOLD);selection_ms=1000*(perf_counter()-t0)
    if sub.rank==0:return dict(base=base,sub=sub,arms={},fit_ms=fit_ms,selection_ms=selection_ms,refit_ms=0.)
    r=sub.rank
    controls={k:fixed_subspace(q,fold,r,method=k,threshold=THRESHOLD)for k in ("prefix","axis","mean")}
    x=(X-base.base.xm)/base.base.xs;y=(Y-base.base.ym)/base.base.ys;mu=weights(g)@y
    # Strong direct dense regression projected to the exact same selected
    # target basis. At serving time its projection can be pre-composed
    # to the same d_s x r factor bytes.
    M,t,f=grouped_select(x,y,g)
    base_pred=lambda a:base.base.model.predict((a-base.base.xm)/base.base.xs)
    arms={"arbitrary":(sub.target_basis,sub.worst_principal_support,base_pred,False)}
    for k,s in controls.items():arms[k]=(s.target_basis,s.worst_principal_support,base_pred,False)
    arms["projected_full"]=(sub.target_basis,sub.worst_principal_support,
                            lambda a:((a-base.base.xm)/base.base.xs)@M+t,False)
    arms["projected_mean"]=(sub.target_basis,sub.worst_principal_support,
                            lambda a:np.broadcast_to(mu,(len(a),len(mu))),True)
    t0=perf_counter();refit=base if r==rank else fit_influence(X,Y,g,task=task,kind="rank",rank=r,scale_reference=reference)
    refit_ms=1000*(perf_counter()-t0)
    rq=refit.base.model.Q
    if len(rq)==r:
        _,A=common_support(rq,fold_bases(refit))
        support=worst_support(A,np.eye(r))
        # FIT standardization same for both base/refit. This independent
        # lower-rank fit is a stronger control than blindly truncating.
        arms["refit_rank"]=(rq,support,lambda a:refit.base.model.predict((a-refit.base.xm)/refit.base.xs),False)
    return dict(base=base,sub=sub,arms=arms,mu=mu,fit_ms=fit_ms,selection_ms=selection_ms,refit_ms=refit_ms)

def evaluate(f,cx,cy,cg,hx,hy,hg,*,tolerance,min_groups,meta):
    base=f["base"];sub=f["sub"];rows=[]
    if set(base.fit_groups)&(set(cg)|set(hg))or set(cg)&set(hg):raise AssertionError("independence")
    common=dict(**meta,base_rank=base.base.model.effective_rank,
                selected_rank=0 if sub is None else sub.rank,rank_upper_bound=0 if sub is None else sub.rank_upper_bound,
                globally_maximal_rank=False if sub is None else sub.optimal_rank_certified,
                method=None if sub is None else sub.method,candidates=0 if sub is None else sub.candidates_evaluated,
                angular_candidates=0 if sub is None else sub.angular_candidates,
                fit_ms=f["fit_ms"],selection_ms=f["selection_ms"],refit_ms=f["refit_ms"],
                held=len(hx),cal=len(cx),execution_permitted=False)
    if sub is None or sub.rank==0:return [dict(**common,arm="arbitrary",status="no_certified_stable_subspace",
                support=0.,served=0,correct=0,projected_error=None,held_coverage=None,cal_coverage=None,
                cal_gain=None,cal_max=None,map_bytes=0)]
    yc=(cy-base.base.ym)/base.base.ys;yh=(hy-base.base.ym)/base.base.ys
    mu=f["mu"];w=weights(cg);wh=weights(hg)
    def coverage(y,b,w):
        z=y-mu;known=float(w@np.sum((z@b.T)**2,axis=1));total=float(w@np.sum(z*z,axis=1))
        return known/total if total>1e-14 else 0.
    for name,(b,support,predict,is_mean)in f["arms"].items():
        pc=predict(cx);ph=predict(hx)
        ce=np.sqrt(np.mean(((pc-yc)@b.T)**2,axis=1));he=np.sqrt(np.mean(((ph-yh)@b.T)**2,axis=1))
        cov=coverage(yc,b,w);hcov=coverage(yh,b,wh)
        baseline=float(w@np.mean(((yc-mu)@b.T)**2,axis=1))
        gain=1.-float(w@(ce**2))/baseline if baseline>1e-14 else -1.
        if len(set(cg))<min_groups:status="insufficient_independent_cal"
        elif support<THRESHOLD+_GUARD:status="unstable_subspace"
        elif cov<.20:status="insufficient_cal_coverage"
        elif float(np.max(ce))>tolerance:status="cal_refused_no_retry"
        elif not is_mean and gain<.05:status="no_cal_gain_over_mean"
        else:status="qualified_candidate_only"
        served=len(he)if status=="qualified_candidate_only"else 0
        # Same serving rank and precomposed projection width for full ridge.
        # Mean control needs only basis+origin, not a feature matrix.
        mem=8*((0 if is_mean else base.base.xm.size*sub.rank)+b.size+len(mu))
        rows.append(dict(**common,arm=name,status=status,support=support,served=served,
            correct=int(np.sum(he<=tolerance))if served else 0,projected_error=float(wh@he),
            held_coverage=hcov,cal_coverage=cov,cal_gain=gain,cal_max=float(np.max(ce)),map_bytes=mem))
    return rows

def hapt(path):
    data,users=records(path);rows=[]
    for seed in HSEEDS:
        F,C,H=fold(users,seed);g=np.asarray(F)
        for edge in EDGES:
            X,Y=xy(data,F,(edge,));cx,cy=xy(data,C,(edge,));hx,hy=xy(data,H,(edge,))
            a,b=path_for(edge);ax,_=xy(data,F,(a,));_,by=xy(data,F,(b,))
            for scope,x,y in (("known",X,Y),("held_endpoint",ax,by)):
                fam=build(x,y,g,task="hapt",rank=2)
                rows.extend(evaluate(fam,cx,cy,C,hx,hy,H,tolerance=.25,min_groups=3,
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
            gm=build(X[fi],Y[fi],g[fi],task="wisdm",rank=4)
            for activity in activities:
                f=fi[act[fi]==activity];c=ci[act[ci]==activity];h=hi[act[hi]==activity]
                if not len(h):continue
                scope="global_known"if activity in known else "global_held_activity"
                meta=dict(dataset="wisdm",seed=seed,scope=scope,activity=activity,device=src)
                rows.extend(evaluate(gm,X[c],Y[c],g[c],X[h],Y[h],g[h],tolerance=1.5,min_groups=6,meta=meta))
                if activity in known and len(set(g[f]))>=5:
                    rank=min(4,len(set(g[f]))-3)
                    lm=build(X[f],Y[f],g[f],task="wisdm",rank=rank,reference=(X[fi],Y[fi],g[fi]))
                    rows.extend(evaluate(lm,X[c],Y[c],g[c],X[h],Y[h],g[h],tolerance=1.5,min_groups=6,
                                          meta={**meta,"scope":"local_known"}))
    return rows

def summarize(rows):
    out=[];key=lambda r:(r["dataset"],r["scope"],r.get("device",""),r["arm"])
    for k in sorted(set(map(key,rows))):
        rr=[r for r in rows if key(r)==k];diag=[r for r in rr if r["projected_error"]is not None]
        out.append(dict(dataset=k[0],scope=k[1],device=k[2],arm=k[3],panels=len(rr),
                        no_subspace=sum(r["selected_rank"]==0 for r in rr),
                        reduced=sum(0<r["selected_rank"]<r["base_rank"]for r in rr),
                        stable=sum(r["support"]>=THRESHOLD+_GUARD for r in rr),
                        selected_rank=sum(r["selected_rank"]for r in rr)/len(rr),
                        globally_maximal=sum(r["globally_maximal_rank"]for r in rr),
                        served=sum(r["served"]for r in rr),correct=sum(r["correct"]for r in rr),
                        held=sum(r["held"]for r in rr),mean_projected_error=None if not diag else float(np.mean([r["projected_error"]for r in diag])),
                        mean_held_coverage=None if not diag else float(np.mean([r["held_coverage"]for r in diag])),
                        selection_median_ms=median(r["selection_ms"]for r in rr)))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True)
    p.add_argument("--descriptors",type=Path,required=True);a=p.parse_args()
    doc=json.loads(a.descriptors.read_bytes());rows=hapt(a.hapt)
    print("HAPT complete",file=__import__("sys").stderr,flush=True)
    rows+=wisdm(doc);print("WISDM complete",file=__import__("sys").stderr,flush=True)
    print(json.dumps(dict(version="goa.stable-subspace.v1",rows=rows,summary=summarize(rows),
        hapt_sha=HAPT_SHA,wisdm_descriptor_sha=sha256(json.dumps(doc,sort_keys=True,allow_nan=False).encode()).hexdigest()),
        sort_keys=True,indent=2,allow_nan=False))

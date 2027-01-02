"""Empirical nested FIT-only risk/map-cost policy, untouched independent CAL.

Same prior real HAPT/WISDM source data, fixed folds and physical targets.
Static mean/low-rank/full receive the same maximum CAL budget as selected
policy. Selection occurs before CAL, zero fallback; failed FIT may skip
CAL entirely. Numerical approximations only; no HKB/native claim.
"""
from __future__ import annotations

import argparse,json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np

from .risk_compute_selection import (
    MODELS,POLICIES,fit_outer,risk_table,decide,qualify,numeric_cost)
from .benchmark_hapt_cross_space import records,xy,fold,path_for,EDGES,SEEDS as HSEEDS,HAPT_SHA
from .benchmark_wisdm_interspace import arrays,SEEDS as WSEEDS
from .wisdm_interspace import VERSION,WISDM_SHA


def family_info(f,ident,thresholds):
    return dict(id=ident,fit_groups=len(f.group_ids),fit_ms=f.fit_ms,
                final_family_fit_ms=f.final.fit_ms,outer_fits=f.outer_training_fits,
                scale_bytes=f.final.scale_bytes,full_budget=f.final.full_budget,
                compact_budget=f.final.compact_budget,
                models={k:dict(map_bytes=numeric_cost(v)[0],multiply_adds=numeric_cost(v)[1],
                              unknown_target_rank=numeric_cost(v)[2],
                              rank=getattr(v,"effective_rank",None),
                              fraction=getattr(v,"fraction",None))for k,v in f.final.models.items()},
                risks={str(t):{k:asdict(v)for k,v in risk_table(f,t).items()}for t in thresholds},
                decisions={str(t):{p:asdict(decide(f,t,p))for p in POLICIES}for t in thresholds})


def score(f,ident,scope,thresholds,cal_x,cal_y,cal_g,held_x,held_y,held_g,min_cal_groups,
          support_x=None,support_y=None,support_g=None,**meta):
    rows=[]
    for thr in thresholds:
        choices={p:decide(f,thr,p).model for p in POLICIES}
        choices.update({"fixed_"+m:m for m in MODELS})
        tab=risk_table(f,thr)
        for policy,name in choices.items():
            q=qualify(f.final,name,tolerance=thr,cal_x=cal_x,cal_y=cal_y,cal_groups=cal_g,
                held_x=held_x,held_y=held_y,held_groups=held_g,min_cal_groups=min_cal_groups,support_x=support_x,
                support_y=support_y,support_groups=support_g)
            cost=(0,0,0)if name is None else numeric_cost(f.final.models[name])
            if name is None:
                unqualified=None
                cal_observation_count=0
            else:
                unqualified=float(np.mean(f.final.errors(name,held_x,held_y)))
                cal_observation_count=len(cal_x)+(0 if support_x is None else len(support_x))
            rows.append(dict(family=ident,scope=scope,threshold=thr,policy=policy,selected=name,
                map_bytes=cost[0],multiply_adds=cost[1],unknown_target_rank=cost[2],
                fit_loss=None if name is None else tab[name].loss,
                fit_failure=None if name is None else tab[name].fail_rate,
                diagnostic_held_mean_error=unqualified,
                cal_observations=cal_observation_count,**asdict(q),**meta))
    return rows


def hapt(path):
    data,users=records(path);rows=[];families=[]
    thresholds=(15.,30.,45.)
    for seed in HSEEDS:
        F,C,H=fold(users,seed);g=np.asarray(F)
        for edge in EDGES:
            X,Y=xy(data,F,(edge,));VX,VY=xy(data,C,(edge,));HX,HY=xy(data,H,(edge,))
            known=fit_outer(X,Y,g,task="hapt",compact_rank=1)
            ident=f"hapt:{seed}:known:{edge}"
            families.append(family_info(known,ident,thresholds))
            rows.extend(score(known,ident,"known_transition",thresholds,VX,VY,C,HX,HY,H,3,
                               dataset="hapt",seed=seed,edge=edge))
            a,b=path_for(edge)
            ax,_=xy(data,F,(a,));_,by=xy(data,F,(b,))
            av,_=xy(data,C,(a,));_,bv=xy(data,C,(b,))
            endpoint=fit_outer(ax,by,g,task="hapt",compact_rank=1)
            ident=f"hapt:{seed}:endpoint:{edge}"
            families.append(family_info(endpoint,ident,thresholds))
            rows.extend(score(endpoint,ident,"held_transition_endpoint",thresholds,VX,VY,C,HX,HY,H,3,
                support_x=av,support_y=bv,support_g=C,dataset="hapt",seed=seed,edge=edge))
    return rows,families


def wisdm(doc,*,include_local=True):
    if doc["version"]!=VERSION or doc["inner_sha"]!=WISDM_SHA:
        raise ValueError("pinned descriptors")
    user,act,data=arrays(doc);users=sorted(set(user));activities=sorted(set(act));rows=[];families=[]
    thresholds=(1.,1.5,2.)
    for seed in WSEEDS:
        rng=np.random.default_rng(seed);u=rng.permutation(users);aid=rng.permutation(activities)
        F,C,H=tuple(map(int,u[:20])),tuple(map(int,u[20:35])),tuple(map(int,u[35:]))
        known=tuple(map(str,aid[:12]))
        fi=np.flatnonzero(np.isin(user,F)&np.isin(act,known))
        ci=np.flatnonzero(np.isin(user,C));hi=np.flatnonzero(np.isin(user,H))
        for src,dst in (("phone","watch"),("watch","phone")):
            X=data[src,"invariant"].mean(axis=1);Y=data[dst,"invariant"].mean(axis=1)
            global_family=fit_outer(X[fi],Y[fi],user[fi],task="wisdm",compact_rank=2)
            ident=f"wisdm:{seed}:{src}:global"
            families.append(family_info(global_family,ident,thresholds))
            for activity in activities:
                f=fi[act[fi]==activity];c=ci[act[ci]==activity];h=hi[act[hi]==activity]
                if not len(h):continue
                scope="global_known_activity"if activity in known else "global_held_activity"
                rows.extend(score(global_family,ident,scope,thresholds,
                    X[c],Y[c],user[c],X[h],Y[h],user[h],6,
                    dataset="wisdm",seed=seed,source_device=src,target_device=dst,activity=activity))
                if include_local and activity in known and len(set(user[f]))>=5:
                    local=fit_outer(X[f],Y[f],user[f],task="wisdm",compact_rank=2,
                                   scale_reference=(X[fi],Y[fi],user[fi]))
                    lid=f"wisdm:{seed}:{src}:local:{activity}"
                    families.append(family_info(local,lid,thresholds))
                    rows.extend(score(local,lid,"local_known_activity",thresholds,
                    X[c],Y[c],user[c],X[h],Y[h],user[h],6,
                    dataset="wisdm",seed=seed,source_device=src,target_device=dst,activity=activity))
    return rows,families


def summarize(rows,families):
    lookup={f["id"]:f for f in families}
    keys=sorted({(r["dataset"],r["scope"],r.get("source_device",""),r["threshold"],r["policy"])for r in rows})
    out=[]
    for dataset,scope,dev,thr,policy in keys:
        rr=[r for r in rows if (r["dataset"],r["scope"],r.get("source_device",""),r["threshold"],r["policy"])==
                                (dataset,scope,dev,thr,policy)]
        served=sum(r["served"]for r in rr);correct=sum(r["correct"]for r in rr)
        families_used=sorted({r["family"]for r in rr})
        counts={}
        for ident in families_used:
            # One selected family per scope, not each repeated activity.
            one=next(r for r in rr if r["family"]==ident)
            k=str(one["selected"]);counts[k]=counts.get(k,0)+1
        out.append(dict(dataset=dataset,scope=scope,source_device=dev,threshold=thr,policy=policy,
            panels=len(rr),fit_families=len(families_used),selection_counts=counts,
            all_held=sum(r["total"]for r in rr),served=served,correct=correct,errors_served=served-correct,
            fit_refused=sum(r["status"]=="fit_refused"for r in rr),
            cal_refused=sum(r["status"]=="cal_refused_no_retry"for r in rr),
            insufficient_cal=sum(r["status"]=="insufficient_independent_cal"for r in rr),
            qualified_panels=sum(r["status"]=="qualified_candidate_only"for r in rr),
            cal_observations=sum(r["cal_observations"]for r in rr),
            served_mean_map_bytes=None if not served else sum(r["map_bytes"]*r["served"]for r in rr)/served,
            served_mean_multiply_adds=None if not served else sum(r["multiply_adds"]*r["served"]for r in rr)/served,
            served_unknown_target_rows=sum(r["served"]for r in rr if r["unknown_target_rank"]>0),
            total_nested_family_fit_ms=sum(lookup[i]["fit_ms"]for i in families_used)))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--hapt",type=Path,required=True)
    p.add_argument("--descriptors",type=Path,required=True)
    p.add_argument("--no-local",action="store_true")
    a=p.parse_args()
    doc=json.loads(a.descriptors.read_bytes())
    h,hf=hapt(a.hapt);w,wf=wisdm(doc,include_local=not a.no_local)
    rows=h+w;families=hf+wf
    print(json.dumps(dict(version="goa.risk-compute-selection.v1",
        hapt_archive_sha=HAPT_SHA,wisdm_descriptor_sha=sha256(json.dumps(doc,sort_keys=True,allow_nan=False).encode()).hexdigest(),
        max_fit_failure=.2,hapt_split_seeds=HSEEDS,wisdm_split_seeds=WSEEDS,
        families=families,rows=rows,summary=summarize(rows,families)),
        sort_keys=True,indent=2,allow_nan=False))

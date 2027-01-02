"""Actual staged FIT mean early stop on CSA10 primary real-data panels."""
from __future__ import annotations
import argparse,json,lzma
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from .risk_compute_selection import fit_family,qualify,numeric_cost
from .staged_fit_selection import fit_staged
from .benchmark_hapt_cross_space import records,xy,fold,path_for,EDGES,SEEDS as HSEEDS,HAPT_SHA
from .benchmark_wisdm_interspace import arrays,SEEDS as WSEEDS,weights,moments
from .wisdm_interspace import VERSION,WISDM_SHA

def timed_staged(X,Y,g,*,task,compact_rank,tolerance,scale_reference=None):
    f=fit_staged(X,Y,g,task=task,compact_rank=compact_rank,tolerance=tolerance,
                 scale_reference=scale_reference)
    # Strong direct full baseline: only final FIT ridge and its inner λ CV.
    t0=perf_counter();s=None;sg=()
    if scale_reference is not None:
        rx,ry,rg=scale_reference;w=weights(rg)
        s=(*moments(rx,w),*moments(ry,w));sg=tuple(sorted(set(rg)))
    direct=fit_family(X,Y,g,task=task,compact_rank=compact_rank,scaling=s,scaling_groups=sg,
                      models_requested=("full",))
    return f,direct,1000*(perf_counter()-t0)

def family_info(item,ident,thresholds):
    f,direct,dms=item
    return dict(id=ident,fit_groups=len(f.nested.group_ids),fit_ms=f.fit_ms,
                mean_probe_ms=f.mean_probe_ms,mean_only=f.mean_only,
                mean_folds=f.mean_folds,expensive_folds=f.expensive_folds,
                direct_full_fit_ms=dms,selected=f.decision.model,
                fit_risk=None if f.decision.fit_risk is None else asdict(f.decision.fit_risk))

def score(item,ident,scope,thresholds,cal_x,cal_y,cal_g,held_x,held_y,held_g,min_cal_groups,
          support_x=None,support_y=None,support_g=None,**meta):
    f,direct,_=item
    rows=[]
    for policy,name,family in (("staged_cost_full",f.decision.model,f.nested.final),
                               ("direct_full","full",direct)):
        q=qualify(family,name,tolerance=thresholds[0],cal_x=cal_x,cal_y=cal_y,cal_groups=cal_g,
                  held_x=held_x,held_y=held_y,held_groups=held_g,min_cal_groups=min_cal_groups,
                  support_x=support_x,support_y=support_y,support_groups=support_g)
        cost=(0,0,0)if name is None else numeric_cost(family.models[name])
        rows.append(dict(family=ident,scope=scope,threshold=thresholds[0],policy=policy,selected=name,
                         map_bytes=cost[0],multiply_adds=cost[1],unknown_target_rank=cost[2],
                         cal_observations=0 if name is None else len(cal_x)+(0 if support_x is None else len(support_x)),
                         **asdict(q),**meta))
    return rows

def hapt(path):
    data,users=records(path);rows=[];families=[]
    thresholds=(30.,)
    for seed in HSEEDS:
        F,C,H=fold(users,seed);g=np.asarray(F)
        for edge in EDGES:
            X,Y=xy(data,F,(edge,));VX,VY=xy(data,C,(edge,));HX,HY=xy(data,H,(edge,))
            known=timed_staged(X,Y,g,task="hapt",compact_rank=1,tolerance=thresholds[0])
            ident=f"hapt:{seed}:known:{edge}"
            families.append(family_info(known,ident,thresholds))
            rows.extend(score(known,ident,"known_transition",thresholds,VX,VY,C,HX,HY,H,3,
                               dataset="hapt",seed=seed,edge=edge))
            a,b=path_for(edge)
            ax,_=xy(data,F,(a,));_,by=xy(data,F,(b,))
            av,_=xy(data,C,(a,));_,bv=xy(data,C,(b,))
            endpoint=timed_staged(ax,by,g,task="hapt",compact_rank=1,tolerance=thresholds[0])
            ident=f"hapt:{seed}:endpoint:{edge}"
            families.append(family_info(endpoint,ident,thresholds))
            rows.extend(score(endpoint,ident,"held_transition_endpoint",thresholds,VX,VY,C,HX,HY,H,3,
                support_x=av,support_y=bv,support_g=C,dataset="hapt",seed=seed,edge=edge))
    return rows,families


def wisdm(doc,*,include_local=True):
    if doc["version"]!=VERSION or doc["inner_sha"]!=WISDM_SHA:
        raise ValueError("pinned descriptors")
    user,act,data=arrays(doc);users=sorted(set(user));activities=sorted(set(act));rows=[];families=[]
    thresholds=(1.5,)
    for seed in WSEEDS:
        rng=np.random.default_rng(seed);u=rng.permutation(users);aid=rng.permutation(activities)
        F,C,H=tuple(map(int,u[:20])),tuple(map(int,u[20:35])),tuple(map(int,u[35:]))
        known=tuple(map(str,aid[:12]))
        fi=np.flatnonzero(np.isin(user,F)&np.isin(act,known))
        ci=np.flatnonzero(np.isin(user,C));hi=np.flatnonzero(np.isin(user,H))
        for src,dst in (("phone","watch"),("watch","phone")):
            X=data[src,"invariant"].mean(axis=1);Y=data[dst,"invariant"].mean(axis=1)
            global_family=timed_staged(X[fi],Y[fi],user[fi],task="wisdm",compact_rank=2,tolerance=thresholds[0])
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
                    local=timed_staged(X[f],Y[f],user[f],task="wisdm",compact_rank=2,tolerance=thresholds[0],
                                   scale_reference=(X[fi],Y[fi],user[fi]))
                    lid=f"wisdm:{seed}:{src}:local:{activity}"
                    families.append(family_info(local,lid,thresholds))
                    rows.extend(score(local,lid,"local_known_activity",thresholds,
                    X[c],Y[c],user[c],X[h],Y[h],user[h],6,
                    dataset="wisdm",seed=seed,source_device=src,target_device=dst,activity=activity))
    return rows,families



def summarize(rows,prior):
    key=lambda r:(r["dataset"],r["scope"],r.get("source_device",""),r["threshold"],r["policy"])
    rr=rows+[r for r in prior if r["threshold"]==(30. if r["dataset"]=="hapt" else 1.5)]
    out=[]
    for k in sorted(set(map(key,rr))):
        group=[r for r in rr if key(r)==k];served=sum(r["served"] for r in group)
        out.append(dict(dataset=k[0],scope=k[1],source_device=k[2],threshold=k[3],policy=k[4],
                        served=served,correct=sum(r["correct"] for r in group),total=sum(r["total"] for r in group),
                        cal_observations=sum(r["cal_observations"] for r in group),
                        fit_refusals=sum(r["status"]=="fit_refused" for r in group),
                        cal_refusals=sum(r["status"]=="cal_refused_no_retry" for r in group),
                        served_map_bytes=None if not served else sum(r["map_bytes"]*r["served"] for r in group)/served))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True)
    p.add_argument("--descriptors",type=Path,required=True);p.add_argument("--prior",type=Path,required=True)
    a=p.parse_args();doc=json.loads(a.descriptors.read_bytes());prior=json.loads(lzma.decompress(a.prior.read_bytes()))
    h,hf=hapt(a.hapt);print("HAPT complete",file=__import__("sys").stderr,flush=True)
    w,wf=wisdm(doc);print("WISDM complete",file=__import__("sys").stderr,flush=True)
    rows=h+w;families=hf+wf;pf={v["id"]:v for v in prior["families"]}
    for f in families:
        old=pf[f["id"]];t="30.0" if f["id"].startswith("hapt") else "1.5"
        if not f["mean_only"] and f["selected"]!=old["decisions"][t]["cost_full"]["model"]:
            raise AssertionError("fallback selection parity")
        if f["selected"] is not None:
            if f["fit_risk"]!=old["risks"][t][f["selected"]]:
                raise AssertionError("FIT risk parity")
        f["prior_nested_fit_ms"]=old["fit_ms"];f["prior_expensive_folds"]=old["outer_fits"]+1
    def rk(r):return(r["family"],r["scope"],r.get("activity",""),r["threshold"],r["policy"])
    lookup={rk(r):r for r in prior["rows"]};mf={f["id"]:f for f in families}
    for r in rows:
        k=rk(r);policy="fixed_full" if r["policy"]=="direct_full" else ("fixed_mean" if mf[r["family"]]["mean_only"] else "cost_full")
        old=lookup[(*k[:-1],policy)]
        for field in ("selected","served","correct","total","status","cal_max","support_max","map_bytes","multiply_adds","unknown_target_rank","cal_observations"):
            if r[field]!=old[field]:raise AssertionError((k,field,r[field],old[field]))
    print(json.dumps(dict(version="goa.fit-staged.v1",mean_fail_limit=.05,mean_loss_limit=.25,
       families=families,rows=rows,summary=summarize(rows,prior["rows"]),hapt_archive_sha=HAPT_SHA,
       wisdm_descriptor_sha=sha256(json.dumps(doc,sort_keys=True,allow_nan=False).encode()).hexdigest()),
       sort_keys=True,indent=2,allow_nan=False))

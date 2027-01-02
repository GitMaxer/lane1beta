"""Second empirical dataset stress: 3D HAPT rank-one compression.

One rank-one map has 72 numeric bytes vs full 96. FIT-only lambda selection,
same participant/held edge scopes as CSA-04; mean fallback and full ridge
strong controls. Target complement remains unobserved by the projection.
"""
import argparse,json
from statistics import median
from pathlib import Path
from time import perf_counter

import numpy as np
from .benchmark_hapt_cross_space import records,xy,fold,path_for,model,angles,EDGES,SEEDS,HAPT_SHA,threshold_summary
from .reduced_rank_interspace import select_rank_family


def evaluate(name,m,regime,edge,seed,cal_x,cal_y,held_x,held_y,support=None,train_ms=0.):
    ce=angles(m.predict(cal_x),cal_y);he=angles(m.predict(held_x),held_y)
    usable=not hasattr(m,"status")or m.status=="candidate_only"
    r=dict(model=name,regime=regime,edge=edge,seed=seed,
           map_bytes=m.map_bytes,train_ms=train_ms,held_mean=float(np.mean(he)),
           held_angles=list(map(float,he)),thresholds=threshold_summary(
                 ce,he,usable=usable,component_cal=support))
    if hasattr(m,"effective_rank"):
        r.update(rank=m.effective_rank,unknown_target_rank=m.unknown_target_rank,
                 fraction=m.fraction)
    return r


def run(path):
    data,users=records(path);rows=[]
    for seed in SEEDS:
        F,C,H=fold(users,seed)
        for edge in EDGES:
            X,Y=xy(data,F,(edge,));VX,VY=xy(data,C,(edge,));HX,HY=xy(data,H,(edge,))
            groups=np.asarray(F)
            for name in ("mean","ridge"):
                m=model(name,X,Y)
                rows.append(evaluate(name,m,"known_transition",edge,seed,VX,VY,HX,HY,train_ms=m.fit_ms))
            t0=perf_counter();m=select_rank_family(X,Y,groups,ranks=(1,)).best_rank
            rows.append(evaluate("rank1",m,"known_transition",edge,seed,VX,VY,HX,HY,
                                 train_ms=1000*(perf_counter()-t0)))
            a,b=path_for(edge)
            ax,_=xy(data,F,(a,));_,by=xy(data,F,(b,))
            av,_=xy(data,C,(a,));_,bv=xy(data,C,(b,))
            for name in ("mean","ridge"):
                m=model(name,ax,by)
                rows.append(evaluate(name,m,"held_transition_endpoint",edge,seed,VX,VY,HX,HY,
                                     support=angles(m.predict(av),bv),train_ms=m.fit_ms))
            t0=perf_counter();m=select_rank_family(ax,by,groups,ranks=(1,)).best_rank
            wall=1000*(perf_counter()-t0)
            rows.append(evaluate("rank1",m,"held_transition_endpoint",edge,seed,VX,VY,HX,HY,
                                 support=angles(m.predict(av),bv),train_ms=wall))
    summary=[]
    for scope in ("known_transition","held_transition_endpoint"):
        for name in ("mean","ridge","rank1"):
            rr=[r for r in rows if r["regime"]==scope and r["model"]==name]
            thresholds={}
            for t in ("15","30","45"):
                q=[r for r in rr if r["thresholds"][t]["cal_qualified"]]
                c=[r for r in rr if r["thresholds"][t]["component_qualified"]]
                thresholds[t]=dict(qualified_panels=len(q),
                    correct=sum(r["thresholds"][t]["held_correct"]for r in q),
                    served=sum(r["thresholds"][t]["held_count"]for r in q),
                    support_only_correct=sum(r["thresholds"][t]["held_correct"]for r in c),
                    support_only_served=sum(r["thresholds"][t]["held_count"]for r in c),
                    all_held=sum(r["thresholds"][t]["held_count"]for r in rr))
            summary.append(dict(scope=scope,model=name,panels=len(rr),
                held_mean_angle=float(np.mean([r["held_mean"]for r in rr])),
                map_bytes_min=min(r["map_bytes"]for r in rr),map_bytes_max=max(r["map_bytes"]for r in rr),
                train_median_ms=median(r["train_ms"]for r in rr),thresholds=thresholds))
    return dict(version="goa.hapt-reduced-rank.v1",dataset_sha=HAPT_SHA,split_seeds=SEEDS,
                participants=len(users),unique_events=len(data),
                rows=rows,summary=summary)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.hapt),sort_keys=True,indent=2,allow_nan=False))

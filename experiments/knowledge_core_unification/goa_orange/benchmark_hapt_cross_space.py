"""Empirical GOA applicability stress, before→after gravity orientation only.

HAPT real raw sensor windows; no HKB/source-authenticity or language claim.
FIT/CAL/HELD participant-disjoint inside each split. Known transition
contexts and separately held transition edges with explicit two-step maps.
No transition-motion samples, after signal or held edge used during fitting.
"""
from __future__ import annotations

import argparse,json
from dataclasses import dataclass
from math import sin,pi
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from ..orange_morphogenesis.hapt_observed_transitions import load,HAPT_SHA,PHRASES
from .ridge_selection import select_batched
from .cross_space_robust import fit_consensus


SEEDS=tuple(range(8511,8523))
THRESHOLDS=(15.,30.,45.)
# From the source annotation's explicitly provided transition type.
EDGES={7:("stand","sit"),8:("sit","stand"),9:("sit","lie"),
       10:("lie","sit"),11:("stand","lie"),12:("lie","stand")}
REVERSE={pair:k for k,pair in EDGES.items()}


def normalize(x):
    a=np.asarray(x,dtype=float)
    n=np.linalg.norm(a,axis=-1,keepdims=True)
    # A degenerate prediction stays explicitly invalid, never a unit vector
    # manufactured from an arbitrary coordinate.
    return np.divide(a,n,out=np.full_like(a,np.nan),where=n>1e-12)


def angles(p,y):
    p,y=normalize(p),normalize(y)
    q=np.sum(p*y,axis=-1)
    return np.where(np.isfinite(q),np.degrees(np.arccos(np.clip(q,-1,1))),180.)


@dataclass(frozen=True)
class Model:
    name:str
    matrix:np.ndarray
    translation:np.ndarray
    status:str="candidate_only"
    observations:int=0
    solver_calls:int=1
    fit_ms:float=0.

    @property
    def map_bytes(self):
        # Both SO(3) and rigid/affine use one common 3x3+3 interface.
        return self.matrix.nbytes+self.translation.nbytes

    def predict(self,x):
        if self.status!="candidate_only":
            return np.full_like(np.asarray(x),np.nan,dtype=float)
        return normalize(np.asarray(x)@self.matrix+self.translation)


def model(kind,x,y,*,seed=0):
    t0=perf_counter()
    x,y=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    status="candidate_only";calls=1
    if kind=="identity":
        M,t=np.eye(3),np.zeros(3);calls=0
    elif kind=="mean":
        M,t=np.zeros((3,3)),normalize(y.mean(0))
    elif kind=="so3":
        # Physical rotation on unit sphere; no translation, determinant +1.
        u,s,vt=np.linalg.svd(x.T@y)
        # Rotation not qualified if fit orientations cannot identify all
        # axes. This is conservative on a clustered gravity patch.
        if s[0]<=1e-14 or s[-1]/s[0]<1e-4:
            status="rank_deficient"
        sign=1. if np.linalg.det(u@vt)>0 else -1.
        M=u@np.diag((1.,1.,sign))@vt;t=np.zeros(3)
    elif kind=="rigid":
        xc,yc=x.mean(0),y.mean(0)
        u,s,vt=np.linalg.svd((x-xc).T@(y-yc))
        if s[0]<=1e-14 or s[-1]/s[0]<1e-4:
            status="rank_deficient"
        M=u@vt;t=yc-xc@M
    elif kind=="robust":
        f=fit_consensus(x,y,tolerance=2*sin(pi/12),minimum_fraction=.65,
                        max_hypotheses=64,seed=seed)
        status=f.status;calls=f.solver_calls
        M=np.asarray(f.matrix)if f.matrix else np.eye(3)
        t=np.asarray(f.translation)if f.translation else np.zeros(3)
    elif kind=="ridge":
        choice=select_batched(x,y);q=choice.matrix;M,t=q[:3],q[3];calls=8*len(x)+1
    else:
        raise ValueError(kind)
    return Model(kind,M,t,status,0 if kind=="identity" else len(x),calls,1000*(perf_counter()-t0))


def chain(models,x):
    """Apply one explicitly ordered path; no search or alternative selection."""
    for m in models:
        x=m.predict(x)
    return x


def path_for(target):
    a,c=EDGES[target]
    b=next(state for state in ("stand","sit","lie")if state!=a and state!=c)
    path=(REVERSE[a,b],REVERSE[b,c])
    assert target not in path
    return path


def fold(users,seed):
    u=np.random.default_rng(seed).permutation(users)
    fit,cal,held=tuple(map(int,u[:12])),tuple(map(int,u[12:19])),tuple(map(int,u[19:]))
    assert not(set(fit)&set(cal)or set(fit)&set(held)or set(cal)&set(held))
    return fit,cal,held


def threshold_summary(cal,held,*,usable,component_cal=None):
    """Fixed gates, not a held-tuned accuracy claim."""
    out={}
    for t in THRESHOLDS:
        direct=usable and bool(np.max(cal)<=t)
        components=usable and (component_cal is None or bool(np.max(component_cal)<=t))
        out[str(int(t))]=dict(cal_qualified=bool(direct and components),
                             edge_cal_only=bool(direct),
                             component_qualified=bool(components),
                             held_correct=int(np.sum(held<=t)),
                             held_count=len(held),cal_max=float(np.max(cal)))
    return out


def row_metrics(name,fit_models,vx,vy,hx,hy,*,component_errors=None):
    usable=all(m.status=="candidate_only"for m in fit_models)
    ce=angles(chain(fit_models,vx),vy)
    he=angles(chain(fit_models,hx),hy)
    return dict(model=name,fit_status=tuple(m.status for m in fit_models),
                fit_observations=sum(m.observations for m in fit_models),
                map_bytes=sum(m.map_bytes for m in fit_models),
                fit_ms=sum(m.fit_ms for m in fit_models),
                solver_calls=sum(m.solver_calls for m in fit_models),
                held_mean=float(np.mean(he)),held_median=float(np.median(he)),
                held_max=float(np.max(he)),held_angles=list(map(float,he)),
                thresholds=threshold_summary(ce,he,usable=usable,
                                             component_cal=component_errors))


def records(path):
    events,users=load(path)
    data={}
    for u in users:
        for edge in EDGES:
            event=events[u,edge]
            # No motion or gyro in inputs. Later endpoint is target ground
            # truth only, not a feature. Same immutable raw event receipt.
            x=normalize(event["before"][:,:3].mean(axis=0))
            y=normalize(event["after"][:,:3].mean(axis=0))
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("invalid static gravity proxy")
            data[u,edge]=(event["source"],x,y)
    return data,users


def xy(data,users,edges):
    rows=[data[u,k]for u in users for k in edges]
    return np.asarray([r[1]for r in rows]),np.asarray([r[2]for r in rows])


def run(path):
    data,users=records(path);rows=[]
    kinds=("identity","mean","so3","rigid","robust","ridge")
    for seed in SEEDS:
        fit,cal,held=fold(users,seed)
        direct={}
        triplet={}
        for edge in EDGES:
            fx,fy=xy(data,fit,(edge,))
            vx,vy=xy(data,cal,(edge,))
            hx,hy=xy(data,held,(edge,))
            triplet[edge]=(fx,fy,vx,vy,hx,hy)
            direct[edge]={k:model(k,fx,fy,seed=seed+edge)for k in kinds}
        gx,gy=xy(data,fit,tuple(EDGES))
        g_so3=model("so3",gx,gy);g_ridge=model("ridge",gx,gy)
        for edge in EDGES:
            fx,fy,vx,vy,hx,hy=triplet[edge]
            shuffled=np.random.default_rng(seed+100*edge).permutation(len(fy))
            known=[row_metrics(k,(m,),vx,vy,hx,hy)for k,m in direct[edge].items()]
            known+= [row_metrics("shuffled_so3",(model("so3",fx,fy[shuffled]),),vx,vy,hx,hy),
                       row_metrics("shuffled_ridge",(model("ridge",fx,fy[shuffled]),),vx,vy,hx,hy),
                       row_metrics("global_so3",(g_so3,),vx,vy,hx,hy),
                       row_metrics("global_ridge",(g_ridge,),vx,vy,hx,hy)]
            rows.extend(dict(seed=seed,regime="known_transition",edge=edge,
                             fit_users=fit,cal_users=cal,held_users=held,**r)for r in known)
            # Strict held-edge path: the two models consumed here were
            # independently fit only on their own explicit support edges.
            # The target edge does not contribute to any of these fits.
            first,second=path_for(edge)
            p0,p1=triplet[first],triplet[second]
            held_path=[]
            for kind in ("so3","rigid","robust","ridge"):
                path_models=(direct[first][kind],direct[second][kind])
                component_errors=np.concatenate((
                    angles(path_models[0].predict(p0[2]),p0[3]),
                    angles(path_models[1].predict(p1[2]),p1[3])))
                held_path.append(row_metrics("path_"+kind,path_models,vx,vy,hx,hy,
                                              component_errors=component_errors))
            # Cross-space alternative, not a chained physical trajectory:
            # match the SAME FIT participant's observed outer endpoint of
            # the first support domain with the outer endpoint of the second.
            # Uses 12 paired rows / 24 endpoint windows instead of 24 pairs /
            # 48 windows for two operators. No held-edge observations.
            for kind in ("so3","rigid","robust","ridge"):
                ep=model(kind,p0[0],p1[1],seed=seed+200+edge)
                ec=angles(ep.predict(p0[2]),p1[3])
                held_path.append(row_metrics("endpoint_atlas_"+kind,(ep,),vx,vy,hx,hy,
                                              component_errors=ec))
            ep_shuffle=np.random.default_rng(seed+300*edge).permutation(len(p1[1]))
            ep=model("ridge",p0[0],p1[1][ep_shuffle])
            ec=angles(ep.predict(p0[2]),p1[3])
            held_path.append(row_metrics("endpoint_shuffled_ridge",(ep,),vx,vy,hx,hy,
                                          component_errors=ec))
            # Strong mean baseline from the available transition entering
            # the same target posture. Its own component CAL is also checked.
            mean=direct[second]["mean"]
            mc=angles(mean.predict(p1[2]),p1[3])
            held_path.append(row_metrics("target_posture_mean",(mean,),vx,vy,hx,hy,
                                         component_errors=mc))
            held_path.append(row_metrics("identity",(direct[first]["identity"],),vx,vy,hx,hy))
            # Global baseline trains on the same permitted 5 other edges,
            # never accessing the held edge, with more FIT rows than path.
            permitted=tuple(k for k in EDGES if k!=edge)
            ux,uy=xy(data,fit,permitted)
            gcx,gcy=xy(data,cal,permitted)
            for k in ("so3","ridge"):
                gm=model(k,ux,uy)
                gc=angles(gm.predict(gcx),gcy)
                held_path.append(row_metrics("other_edges_global_"+k,(gm,),vx,vy,hx,hy,
                                             component_errors=gc))
            rows.extend(dict(seed=seed,regime="held_transition",edge=edge,explicit_path=(first,second),
                             fit_users=fit,cal_users=cal,held_users=held,**r)for r in held_path)
    return dict(version="goa.hapt-cross-space.v1",dataset_sha=HAPT_SHA,
                participants=len(users),unique_events=len(data),split_seeds=SEEDS,
                data_sources=[dict(user=u,transition=k,source=r[0])for(u,k),r in data.items()],
                rows=rows,summary=summarize(rows))


def summarize(rows):
    out=[]
    for regime in ("known_transition","held_transition"):
        methods=sorted({r["model"]for r in rows if r["regime"]==regime})
        for name in methods:
            a=[r for r in rows if r["model"]==name and r["regime"]==regime]
            fits=[r for r in a if all(s=="candidate_only"for s in r["fit_status"])]
            per={}
            for t in THRESHOLDS:
                key=str(int(t))
                qualified=[r for r in a if r["thresholds"][key]["cal_qualified"]]
                component=[r for r in a if r["thresholds"][key]["component_qualified"]]
                edge_only=[r for r in a if r["thresholds"][key]["edge_cal_only"]]
                per[key]=dict(qualified_panels=len(qualified),
                    qualified_correct=sum(r["thresholds"][key]["held_correct"]for r in qualified),
                    qualified_count=sum(r["thresholds"][key]["held_count"]for r in qualified),
                    edge_cal_only_panels=len(edge_only),
                    edge_cal_only_correct=sum(r["thresholds"][key]["held_correct"]for r in edge_only),
                    edge_cal_only_count=sum(r["thresholds"][key]["held_count"]for r in edge_only),
                    component_qualified_panels=len(component),
                    component_correct=sum(r["thresholds"][key]["held_correct"]for r in component),
                    component_count=sum(r["thresholds"][key]["held_count"]for r in component),
                    held_all=sum(r["thresholds"][key]["held_count"]for r in a))
            out.append(dict(regime=regime,model=name,panels=len(a),fit_qualified=len(fits),
                      held_mean_angle_all=float(np.mean([r["held_mean"]for r in a])),
                      held_mean_angle_fit_qualified=None if not fits else float(np.mean([r["held_mean"]for r in fits])),
                      fit_median_ms=median(r["fit_ms"]for r in a),
                      map_bytes=a[0]["map_bytes"],thresholds=per))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--hapt",type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(run(args.hapt),sort_keys=True,indent=2,allow_nan=False))

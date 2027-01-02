"""Empirical cross-device geometry, held participants + held activities.

Same participant/activity annotation links coarse source groups (not exact
synchronous or independent truth). Predict actual target-device physical
signature from source-device signature. All source/target scaling, model
selection and fitting use only FIT participants and FIT activities. CAL
can validate a novel activity, never train it. No person identification.
"""
from __future__ import annotations

import argparse,json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from .wisdm_interspace import extract,VERSION,WISDM_SHA,WISDM_OUTER_SHA,PHRASES
from .ridge_selection import CHOICES,select_batched


SEEDS=(9051,9057,9061,9067,9073,9079)
THRESHOLDS=(1.,1.5,2.)
D=12


def weights(groups):
    _,inverse,count=np.unique(groups,return_inverse=True,return_counts=True)
    w=1./count[inverse]
    return w/w.sum()


def moments(X,w):
    mu=w@X
    std=np.sqrt(w@((X-mu)**2))
    return mu,np.maximum(std,.01)


def fit_ridge(X,Y,groups,fraction):
    w=weights(groups)
    xc=w@X;yc=w@Y
    a=X-xc;b=Y-yc
    A=a*np.sqrt(w)[:,None];B=b*np.sqrt(w)[:,None]
    G=A.T@A;C=A.T@B
    scale=float(np.trace(G)/X.shape[1])
    if scale<1e-14:
        return np.zeros((X.shape[1],Y.shape[1])),yc
    if fraction:
        M=np.linalg.solve(G + fraction*scale*np.eye(X.shape[1]),C)
    else:
        M=np.linalg.lstsq(A,B,rcond=None)[0]
    return M,yc-xc@M


def grouped_select(X,Y,groups):
    unique=sorted(set(groups))
    if len(unique)<3:
        raise ValueError("at least three independent FIT groups")
    if len(groups)==len(unique):
        # One FIT row per participant; the original row-level ridge
        # selector is exactly group-disjoint in this special case.
        choice=select_batched(X,Y)
        M=choice.matrix
        return M[:-1],M[-1],choice.fraction
    losses=[]
    for f in CHOICES:
        error=[]
        for u in unique:
            fit=groups!=u
            M,t=fit_ridge(X[fit],Y[fit],groups[fit],f)
            pred=X[~fit]@M+t
            error.append(float(np.mean((pred-Y[~fit])**2)))
        losses.append(float(np.mean(error)))
    f=CHOICES[int(np.argmin(losses))]
    M,t=fit_ridge(X,Y,groups,f)
    return M,t,f


@dataclass(frozen=True)
class DeviceMap:
    M:np.ndarray
    t:np.ndarray
    status:str
    fraction:float|None
    fit_ms:float
    fit_groups:int
    fit_rows:int

    @property
    def map_bytes(self):
        return self.M.nbytes+self.t.nbytes

    def predict(self,x):
        if self.status!="candidate_only":
            return np.full_like(np.asarray(x),np.nan,dtype=float)
        return x@self.M+self.t


def fit(kind,X,Y,groups):
    t0=perf_counter();f=None;status="candidate_only"
    d=X.shape[1]
    if len(set(groups))<3:
        return DeviceMap(np.zeros((d,d)),np.zeros(d),"insufficient_groups",None,0.,len(set(groups)),len(X))
    w=weights(groups)
    xc=w@X;yc=w@Y
    a=X-xc;b=Y-yc
    if kind=="mean":
        M,t=np.zeros((d,d)),yc
    elif kind=="identity":
        M,t=np.eye(d),np.zeros(d)
    elif kind=="rigid":
        u,s,vt=np.linalg.svd((a*w[:,None]).T@b)
        if s[0]<=1e-14 or s[-1]/s[0]<1e-4:
            status="rank_deficient"
        M=u@vt;t=yc-xc@M
    elif kind=="ridge":
        M,t,f=grouped_select(X,Y,groups)
    else:
        raise ValueError(kind)
    return DeviceMap(M,t,status,f,1000*(perf_counter()-t0),len(set(groups)),len(X))


def _context_residual_fit(X,Y,activities,groups,fraction):
    means={}
    rx=np.empty_like(X);ry=np.empty_like(Y)
    for name in sorted(set(activities)):
        mask=activities==name
        w=weights(groups[mask]);xm=w@X[mask];ym=w@Y[mask]
        means[name]=(xm,ym)
        rx[mask]=X[mask]-xm;ry[mask]=Y[mask]-ym
    M,t=fit_ridge(rx,ry,groups,fraction)
    return M,t,means


def context_residual_select(X,Y,activities,groups):
    """FIT-group-selected shared residual map, distinct local origins.

    Every leave-participant-out fold learns its own activity origins on
    that fold's FIT groups. Never center using the held-out group's data.
    Global map parameter count stays d*d+d plus 2*d per local origin pair.
    """
    t0=perf_counter();unique=sorted(set(groups))
    errors=[]
    for f in CHOICES:
        losses=[]
        for u in unique:
            keep=groups!=u
            M,t,means=_context_residual_fit(X[keep],Y[keep],activities[keep],groups[keep],f)
            pred=[];target=[]
            for x,y,name in zip(X[~keep],Y[~keep],activities[~keep],strict=True):
                if name in means:
                    a,b=means[name]
                    pred.append((x-a)@M+t+b);target.append(y)
            if len(pred)!=int(np.sum(~keep)):
                # Do not silently drop a novel activity in a FIT-only fold.
                losses.append(1e6)
            else:
                losses.append(float(np.mean((np.asarray(pred)-target)**2)))
        errors.append(float(np.mean(losses)))
    f=CHOICES[int(np.argmin(errors))]
    M,t,means=_context_residual_fit(X,Y,activities,groups,f)
    owner_bytes=M.nbytes+t.nbytes+sum(a.nbytes+b.nbytes for a,b in means.values())
    wall=1000*(perf_counter()-t0)
    # Map per query compiled from the same shared M and local origin. The
    # actual owner only needs one M, not a d*d copy per activity.
    models={name:DeviceMap(M,b-a@M+t,"candidate_only",f,wall,len(unique),len(X))
            for name,(a,b)in means.items()}
    return models,owner_bytes


def shuffle(values,blocks,seed):
    """Negative pairing control: preserve block marginal, destroy pairing."""
    rng=np.random.default_rng(seed);v=values.copy()
    for b in sorted(set(blocks)):
        ix=np.flatnonzero(blocks==b)
        # Permute distinct rows; a small block may retain one chance match.
        v[ix]=v[rng.permutation(ix)]
    return v


def row_error(pred,target):
    a=np.sqrt(np.mean((pred-target)**2,axis=1))
    return np.where(np.isfinite(a),a,1e6)


def evaluate(model,scope,name,activity,X,Y,VX,VY,cal_groups,held_groups,X1,Y1):
    if len(X)==0:return None
    status=model.status=="candidate_only"
    v=row_error(model.predict(VX),VY) if len(VX)else np.empty(0)
    h=row_error(model.predict(X),Y)
    h1=row_error(model.predict(X1),Y1)
    records={}
    for thr in THRESHOLDS:
        qualified=status and len(set(cal_groups))>=6 and len(v)>0 and float(np.max(v))<=thr
        records[str(thr)]=dict(qualified=bool(qualified),served=int(len(h)) if qualified else 0,
            correct=int(np.sum(h<=thr))if qualified else 0,
            all_held=int(len(h)),diagnostic_correct=int(np.sum(h<=thr)))
    return dict(model=name,scope=scope,activity=activity,fit_status=model.status,
                fit_groups=model.fit_groups,fit_rows=model.fit_rows,fit_ms=model.fit_ms,
                ridge_fraction=model.fraction,map_bytes=model.map_bytes,
                scale_bytes=4*D*8,
                held_groups=list(map(int,held_groups)),cal_groups=list(map(int,cal_groups)),
                held_errors=list(map(float,h)),held_single_window_errors=list(map(float,h1)),
                cal_max=None if not len(v) else float(np.max(v)),thresholds=records)


def arrays(document):
    rows=document["rows"]
    user=np.asarray([r["person"]for r in rows]);act=np.asarray([r["activity"]for r in rows])
    features={}
    for dev in ("phone","watch"):
        for feature in ("raw","invariant"):
            x=np.asarray([r[dev+"_"+feature]for r in rows])
            if x.shape!=(len(rows),2,D)or not np.isfinite(x).all():
                raise ValueError("descriptor width/finite")
            features[dev,feature]=x
    if len(set(zip(user,act,strict=True)))!=len(rows):
        raise ValueError("one participant/activity row")
    return user,act,features


def run(document):
    if document["version"]!=VERSION or document["inner_sha"]!=WISDM_SHA:
        raise ValueError("pinned descriptor source")
    user,act,data=arrays(document)
    users=sorted(set(user));activities=sorted(set(act));rows=[];splits=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        u=rng.permutation(users);aid=rng.permutation(activities)
        F,C,H=tuple(map(int,u[:20])),tuple(map(int,u[20:35])),tuple(map(int,u[35:]))
        known,novel=tuple(map(str,aid[:12])),tuple(map(str,aid[12:]))
        fi=np.flatnonzero(np.isin(user,F)&np.isin(act,known))
        ci=np.flatnonzero(np.isin(user,C));hi=np.flatnonzero(np.isin(user,H))
        splits.append(dict(seed=seed,fit_users=F,cal_users=C,held_users=H,
                           fit_activities=known,held_activities=novel,fit_pairs=len(fi)))
        for src,dst in (("phone","watch"),("watch","phone")):
            # One averaged row per participant/activity source group.
            X0=data[src,"invariant"].mean(axis=1)
            raw0=data[src,"raw"].mean(axis=1)
            Y0=data[dst,"invariant"].mean(axis=1)
            w=weights(user[fi])
            xm,xs=moments(X0[fi],w);rm,rs=moments(raw0[fi],w);ym,ys=moments(Y0[fi],w)
            X=(X0-xm)/xs;R=(raw0-rm)/rs;Y=(Y0-ym)/ys
            X1=(data[src,"invariant"][:,1]-xm)/xs
            R1=(data[src,"raw"][:,1]-rm)/rs
            Y1=(data[dst,"invariant"][:,1]-ym)/ys
            fx,fy=X[fi],Y[fi];fg=user[fi]
            global_models={
               "global_mean":(fit("mean",fx,fy,fg),X,X1),
               "identity":(fit("identity",fx,fy,fg),X,X1),
               "global_rigid":(fit("rigid",fx,fy,fg),X,X1),
               "global_ridge":(fit("ridge",fx,fy,fg),X,X1),
               "global_raw_ridge":(fit("ridge",R[fi],fy,fg),R,R1),
               "global_activity_shuffle_ridge":(fit("ridge",fx,shuffle(fy,act[fi],seed),fg),X,X1),
               "global_participant_shuffle_ridge":(fit("ridge",fx,shuffle(fy,user[fi],seed+1),fg),X,X1),
            }
            shared,shared_bytes=context_residual_select(fx,fy,act[fi],fg)
            shared_shuffle,shared_shuffle_bytes=context_residual_select(
                fx,shuffle(fy,act[fi],seed),act[fi],fg)
            for activity in activities:
                f=fi[act[fi]==activity];c=ci[act[ci]==activity];h=hi[act[hi]==activity]
                if not len(h):continue
                scope="known_activity"if activity in known else "held_activity"
                active=dict(global_models)
                if scope=="known_activity"and len(f)>=3:
                    for m in ("mean","rigid","ridge"):
                        active["local_"+m]=(fit(m,X[f],Y[f],user[f]),X,X1)
                    active["local_shuffled_ridge"]=(fit("ridge",X[f],shuffle(Y[f],act[f],seed),user[f]),X,X1)
                    if activity in shared:
                        active["shared_context_residual_ridge"]=(shared[activity],X,X1)
                        active["shared_context_shuffled_ridge"]=(shared_shuffle[activity],X,X1)
                for name,(m,source,single)in active.items():
                    r=evaluate(m,scope,name,activity,source[h],Y[h],source[c],Y[c],
                        user[c],user[h],single[h],Y1[h])
                    if r is not None:
                        if name=="shared_context_residual_ridge":
                            r["owner_map_bytes"]=shared_bytes
                        elif name=="shared_context_shuffled_ridge":
                            r["owner_map_bytes"]=shared_shuffle_bytes
                        elif name.startswith("local_"):
                            r["owner_map_bytes"]=len(known)*m.map_bytes
                        else:
                            r["owner_map_bytes"]=m.map_bytes
                        rows.append(dict(seed=seed,source_device=src,target_device=dst,**r))
    return dict(version="goa.wisdm-interspace.v1",dataset_sha=WISDM_SHA,
                outer_sha=WISDM_OUTER_SHA,participants=len(users),paired_activity_groups=len(user),
                missing_groups=len(document["missing"]),descriptor_bytes=8*D,
                sources=[{k:r[k]for k in ("person","activity","phone_times","watch_times")}for r in document["rows"]],
                splits=splits,rows=rows,summary=summarize(rows))


def summarize(rows):
    out=[]
    for src in ("phone","watch"):
        for scope in ("known_activity","held_activity"):
            models=sorted({r["model"]for r in rows if r["source_device"]==src and r["scope"]==scope})
            for name in models:
                a=[r for r in rows if r["source_device"]==src and r["scope"]==scope and r["model"]==name]
                usable=[r for r in a if r["fit_status"]=="candidate_only"]
                def mean_errors(key,rr):
                    return None if not rr else float(np.mean([v for r in rr for v in r[key]]))
                per={}
                for thr in THRESHOLDS:
                    k=str(thr)
                    per[k]=dict(qualified_activity_panels=sum(r["thresholds"][k]["qualified"]for r in a),
                       served=sum(r["thresholds"][k]["served"]for r in a),
                       correct=sum(r["thresholds"][k]["correct"]for r in a),
                       all_held=sum(r["thresholds"][k]["all_held"]for r in a),
                       diagnostic_correct=sum(r["thresholds"][k]["diagnostic_correct"]for r in a))
                out.append(dict(source_device=src,scope=scope,model=name,panels=len(a),
                   fit_qualified=len(usable),mean_rmse_fit_qualified=mean_errors("held_errors",usable),
                   single_window_rmse_fit_qualified=mean_errors("held_single_window_errors",usable),
                   map_bytes=a[0]["map_bytes"],owner_map_bytes=max(r["owner_map_bytes"]for r in a),
                   scale_bytes=a[0]["scale_bytes"],
                   fit_median_ms=median(r["fit_ms"]for r in a),thresholds=per))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--wisdm",type=Path)
    p.add_argument("--descriptors",type=Path)
    a=p.parse_args()
    if bool(a.wisdm)==bool(a.descriptors):
        raise ValueError("one pinned archive or previously extracted descriptor file")
    doc=extract(a.wisdm) if a.wisdm else json.loads(a.descriptors.read_bytes())
    raw=json.dumps(doc,sort_keys=True,allow_nan=False).encode()
    result=run(doc);result["descriptor_sha256"]=sha256(raw).hexdigest()
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))

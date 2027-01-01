"""Strong target-only controls with same evidence and guard.
Grant target-only TT/rule/memo the discovered prior-assisted route for free.
Unrestricted target-only tree and exact cell lookup never see held labels.
"""
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from ..purple_hkb_deep_law_jan01.models import select,CAL_MAE,CAL_MAX,WORK_CAP,BYTE_CAP
from ..purple_hkb_local_tt_jan01.patch import Block
from ..purple_hkb_patch_bank_jan01.bank import heap,SHAPE
from ..purple_hkb_mixed_transfer_jan01.gate import errors,EPS
from ..purple_hkb_packed_domains_jan01.domains import slots
from .routes import mask_for,domain_levels,full_support,WHOLE

def local_given_route(target,guard,route,seed):
    data,_=target.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"];gd,_=guard.arrays(8);gx,gy=gd["validate"]
    parts=(0,)if route==WHOLE else(0,1);out={}
    for family in ("tt","rule","memo"):
        prelim=[];mm={}
        for v in parts:
            leaf=(0,route,v);a=mask_for(fx,*leaf);b=mask_for(cx,*leaf);x=fx[a];z=cx[b];levels=domain_levels(*leaf)
            if len(x)<6 or len(z)<12 or not full_support(z,*leaf):mm[str(v)]=dict(ok=False,reason="source support",work=0);continue
            block=Block(tuple((j,tuple(sorted(vs)))for j,vs in enumerate(levels)if len(vs)!=SHAPE[j]))
            s,q=select(family,block.reduce(x),fy[a],block.reduce(z),cy[b],seed+v,shape=block.shape(),work_cap=WORK_CAP//len(parts))
            ok=False
            if s is not None:
                e=errors(s,block.reduce(z),cy[b]);f=errors(s,block.reduce(x),fy[a]);ok=bool(np.all(np.isfinite(e))and e.max()<=EPS and np.all(np.isfinite(f))and f.mean()<=CAL_MAE and f.max()<=EPS)
            mm[str(v)]=dict(**q,ok_target_cal=ok,fit=len(x),cal=len(z))
            if ok:prelim.append((v,s,block,float(e.max())))
        kept=[]
        for v,s,b,q in sorted(prelim,key=lambda x:(x[3],x[0])):
            if heap(tuple(z[1]for z in kept)+ (s,))+256*(len(kept)+1)<=BYTE_CAP:kept.append((v,s,b,q))
        active=[]
        for v,s,block,q in kept:
            leaf=(0,route,v);a=mask_for(gx,*leaf);e=errors(s,block.reduce(gx[a]),gy[a]);q=float(e.max())if len(e)>=12 else float("inf")
            ok=bool(full_support(gx[a],*leaf)and np.isfinite(q)and q<=EPS);mm[str(v)]["guard_max"]=q if np.isfinite(q)else None
            if ok:active.append(v)
        out[family]=dict(guard_active=active,work=sum(v.get("work",0)for v in mm.values()),metrics=mm,heap=heap(tuple(z[1]for z in kept))+256*len(kept))
    return out

def one_hot(x):return np.concatenate([np.eye(n,dtype=float)[x[:,j]]for j,n in enumerate(SHAPE)],axis=1)
def tree_lookup(target,guard):
    data,_=target.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"];gd,_=guard.arrays(8);gx,gy=gd["validate"]
    a=slots(fx)==0;b=slots(cx)==0;c=slots(gx)==0
    x=one_hot(fx[a]);y=fy[a];z=one_hot(cx[b]);g=one_hot(gx[c]);attempts=[];candidates=[]
    for depth in (2,3,4,6,8,None):
        for leaf in (1,2):
            s=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=leaf,random_state=0).fit(x,y)
            # Retained executable tree arrays + 256B proof metadata;
            # Python estimator object excluded for lower-bound favorable control.
            state=s.tree_.__getstate__();nbytes=sum(v.nbytes for v in state.values()if isinstance(v,np.ndarray))+256
            e=np.abs(s.predict(z)-cy[b]);ok=bool(nbytes<=BYTE_CAP and len(z)>=12 and np.isfinite(e).all()and e.max()<=EPS and np.max(np.abs(s.predict(x)-y))<=EPS)
            q=dict(depth=depth,min_leaf=leaf,nodes=s.tree_.node_count,wire_lower_bound=nbytes,cal_max=float(e.max()),target_cal=ok);attempts.append(q)
            if ok:candidates.append((float(e.max()),nbytes,s,q))
    active=False;selected=None
    if candidates:
        _,_,s,selected=min(candidates,key=lambda v:v[:2]);e=np.abs(s.predict(g)-gy[c]);active=bool(len(g)>=12 and np.isfinite(e).all()and e.max()<=EPS);selected={**selected,"guard_max":float(e.max())}
    fitmap={tuple(v):float(y)for v,y in zip(fx[a],fy[a])};known_cal=sum(tuple(v)in fitmap for v in cx[b]);known_guard=sum(tuple(v)in fitmap for v in gx[c])
    return dict(tree=dict(active=active,selected=selected,attempts=attempts),exact_lookup=dict(fit_cells=len(fitmap),cal_known=known_cal,guard_known=known_guard,active=False,raw_lower_bound=14*len(fitmap)+256))

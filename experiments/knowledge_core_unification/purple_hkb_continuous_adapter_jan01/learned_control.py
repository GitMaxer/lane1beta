"""Stronger nonlinear learned category rank-1/2 competitor.
Local Jacobian identifiability only; no globally unique proof or issued law.
Fit-only optimization with target selection-cal then one independent guard.
"""
from itertools import combinations
from time import perf_counter
import numpy as np
from ..purple_hkb_deep_law_jan01.models import SHAPE,WORK_CAP
from ..purple_hkb_mixed_transfer_jan01.gate import EPS
from ..purple_hkb_boolean_route_jan01.lookup import design as base_design
from ..purple_hkb_triple_route_jan01.routes import all_cells
from ..purple_hkb_packed_domains_jan01.domains import slots,slot
from ..purple_hkb_deep_law_jan01.histories import request,coordinates,same
from ..purple_hkb_deep_law_jan01.law import route,recover
from .model import support,tests

def matrix(theta,n,r,anchors):
    free=[j for j in range(n)if j not in anchors];B=theta[:4*(r+1)].reshape(r+1,4);V=np.zeros((n,r))
    for j,k in enumerate(anchors[1:]):V[k,j]=1
    V[free]=theta[4*(r+1):].reshape(len(free),r)
    return B,V,free
def pred_jac(theta,A,z,n,r,anchors):
    B,V,free=matrix(theta,n,r,anchors);v=V[z];P=.5+np.sum(A*(B[0]+v@B[1:]),axis=1)
    J=[A]+[A*v[:,j,None]for j in range(r)];u=A@B[1:].T
    for cat in free:J.append(u*(z==cat)[:,None])
    return P,np.concatenate(J,axis=1)
def robust(M,p):
    s=np.linalg.svd(M,compute_uv=False)
    return len(s)>=p and s[0]>0 and s[p-1]/s[0]>=1e-4,float(s[p-1]/s[0])if len(s)>=p and s[0]>0 else 0.

def compare(tape,guard,lib,seed,work_cap=WORK_CAP):
    try:from scipy.optimize import least_squares
    except ImportError:return None,dict(state='optional SciPy unavailable',work=0)
    t=perf_counter();td,_=tape.arrays(8);gd,_=guard.arrays(8);fx,fy=td['fit'];cx,cy=td['validate'];gx,gy=gd['validate']
    a=slots(fx)==0;c=slots(cx)==0;g=slots(gx)==0;x,y=fx[a],fy[a];z,q=cx[c],cy[c];v,w=gx[g],gy[g]
    cells=all_cells(0);attempts=[];work=0;good=[]
    for f in range(lib.n):
        A=base_design(lib,f,x);C=base_design(lib,f,z);D=base_design(lib,f,cells)
        for k in (2,3,4,5):
            n=SHAPE[k];fs,_=support(x,0,k,4,True);cs,_=support(z,0,k,4)
            if not fs or not cs:continue
            for r in (1,2):
                if r>=n:continue
                p=4*(r+1)+r*(n-r-1)
                if len(x)<p or len(z)<p:continue
                for anchors in combinations(range(n),r+1):
                    for restart in range(2):
                        rem=work_cap-work;per=max(1,len(x)*p*p)
                        limit=min(100,rem//per)
                        if limit<5:break
                        rng=np.random.default_rng(seed+f*100003+k*1009+r*733+sum(j*7**i for i,j in enumerate(anchors))*313+restart)
                        vv=np.linspace(0,1,n)[:,None]if r==1 else rng.normal(size=(n,r))*.5
                        free=[j for j in range(n)if j not in anchors]
                        initv=vv[free].ravel()if restart==0 else rng.normal(size=len(free)*r)
                        theta=np.r_[np.zeros(4*(r+1)),initv]
                        _,V,_=matrix(theta,n,r,anchors);base=np.concatenate([A]+[A*V[x[:,k],j,None]for j in range(r)],axis=1)
                        theta[:4*(r+1)]=np.linalg.lstsq(base,y-.5,rcond=None)[0]
                        fun=lambda p:pred_jac(p,A,x[:,k],n,r,anchors)[0]-y
                        jac=lambda p:pred_jac(p,A,x[:,k],n,r,anchors)[1]
                        try:
                            ls=least_squares(fun,theta,jac=jac,max_nfev=limit,ftol=1e-12,xtol=1e-12,gtol=1e-12)
                            used=ls.nfev*per;work+=used;theta=ls.x;fp,F=pred_jac(theta,A,x[:,k],n,r,anchors);cp,CJ=pred_jac(theta,C,z[:,k],n,r,anchors);dp,DJ=pred_jac(theta,D,cells[:,k],n,r,anchors)
                            fo,_,fe=tests(fp,y);co,_,ce=tests(cp,q);fr,fc=robust(F,p);cr,cc=robust(CJ,p);dr,dc=robust(DJ,p)
                            ok=fo and co and fr and cr and dr and bool(np.isfinite(dp).all()and np.all((dp>=0)&(dp<=1)))
                            m=dict(family=f,axis=k,rank=r,params=p,anchors=anchors,restart=restart,fit_max=fe,cal_max=ce,fit_condition=fc,cal_condition=cc,scope_condition=dc,local_only=True,ok=ok,work=used)
                            attempts.append(m)
                            if ok:good.append((p,ce,f,k,r,anchors,theta,m))
                        except (ValueError,np.linalg.LinAlgError,FloatingPointError):work+=limit*per
    if not good:return None,dict(state='no target fit/cal-qualified local Jacobian competitor',work=work,attempts=attempts,wall_ms=(perf_counter()-t)*1000)
    p,_,f,k,r,anchors,theta,m=min(good,key=lambda a:a[:6]);G=base_design(lib,f,v);pred,J=pred_jac(theta,G,v[:,k],SHAPE[k],r,anchors)
    go,_,ge=tests(pred,w);gr,gc=robust(J,p);gs,sm=support(v,0,k,4)
    ok=go and gr and gs and len(v)>=max(12,p)
    record=dict(state='guard-qualified local-only diagnostic'if ok else'independent guard refused',selected=m,guard_max=ge,guard_condition=gc,guard_support=sm,work=work,attempts=attempts,wall_ms=(perf_counter()-t)*1000,global_identifiability=False)
    return (f,k,r,anchors,theta)if ok else None,record

def held_diagnostic(candidate,mem,w,q,lib,tape=None,guard=None):
    # Actual prefix route and recovered HKB field, no fixture cell supplied
    # to the operator; no issued fact/capability or native action.
    if candidate is None:return dict(emitted=0,refused=sum(slot(s.cell)==0 for s in w.held))
    f,k,r,anchors,theta=candidate;out={'near_exact':0,'wrong':0,'refused':0};owner=mem.owner;assert mem.current()and mem.content_current()
    training=tuple(t for t in (tape,guard)if t is not None)+tuple(lib.source_tapes(f))
    for j,s in enumerate(w.held):
        if slot(s.cell)!=0:continue
        req=request(s);a=route(owner,req.first);b=route(owner,req.second);rec=recover(mem,req.second)
        if a is None or b is None or not same(a.after,b.before)or rec is None or 8 not in rec[0]or any(set(a.groups+b.groups).intersection(t._groups)for t in training):out['refused']+=1;continue
        cell=coordinates(a.row,b.row,req.target,owner.roles);A=base_design(lib,f,np.asarray([cell]));alpha=pred_jac(theta,A,np.asarray([cell[k]]),SHAPE[k],r,anchors)[0][0]
        if not 0<=alpha<=1:out['refused']+=1;continue
        val=np.asarray(rec[0][8][1]);p=(1-alpha)*val+alpha*np.roll(val,1);e=float(np.max(np.abs(p-q[j])))
        out['near_exact'if e<1e-6 else'wrong']+=1
    return out

"""Nonlinear learned low-rank coefficient across unrestricted pair
categories. Strong bounded local-Jacobian diagnostic, no global issuance.
"""
from itertools import combinations
from time import perf_counter
import numpy as np
from ..purple_hkb_deep_law_jan01.models import SHAPE,WORK_CAP
from ..purple_hkb_continuous_adapter_jan01.learned_control import matrix,pred_jac,robust
from ..purple_hkb_boolean_route_jan01.lookup import design as base_design
from ..purple_hkb_triple_route_jan01.routes import all_cells
from ..purple_hkb_packed_domains_jan01.domains import slots,slot
from ..purple_hkb_deep_law_jan01.histories import request,coordinates,same
from ..purple_hkb_deep_law_jan01.law import route,recover
from .model import PAIR_AXES,pair_code,support,tests
def cat(x,a,b):return x[:,a]*SHAPE[b]+x[:,b]
def compare(tape,guard,lib,seed,work_cap=WORK_CAP):
    try:from scipy.optimize import least_squares
    except ImportError:return None,dict(state='optional SciPy unavailable',work=0)
    t=perf_counter();td,_=tape.arrays(8);gd,_=guard.arrays(8);fx,fy=td['fit'];cx,cy=td['validate'];gx,gy=gd['validate']
    a=slots(fx)==0;c=slots(cx)==0;g=slots(gx)==0;x,y=fx[a],fy[a];z,q=cx[c],cy[c];v,w=gx[g],gy[g]
    cells=all_cells(0);attempts=[];work=0;good=[];eligible=[]
    for f in range(lib.n):
        A=base_design(lib,f,x);C=base_design(lib,f,z);D=base_design(lib,f,cells)
        for k,j in PAIR_AXES:
            n=SHAPE[k]*SHAPE[j];axis=pair_code(k,j);fs,_=support(x,0,axis,32,True);cs,_=support(z,0,axis,32)
            if not fs or not cs:continue
            X=cat(x,k,j);Z=cat(z,k,j);Q=cat(cells,k,j);counts=np.bincount(X,minlength=n)
            if np.any(counts==0):continue # unknown learned category feature cannot be identified
            for r in (1,2):
                if r>=n:continue
                p=4*(r+1)+r*(n-r-1)
                if len(x)<p or len(z)<p:continue
                eligible.append((f,k,j,r,p))
                anchors_all=sorted(combinations(range(n),r+1),key=lambda a:(-sum(counts[i]for i in a),a))
                # Bounded deterministic gauge candidates chosen on category
                # metadata counts only; no target label-based anchor search.
                for anchors in anchors_all[:12]:
                    for restart in range(2):
                        rem=work_cap-work;per=max(1,len(x)*p*p);limit=min(100,rem//per)
                        if limit<5:break
                        rng=np.random.default_rng(seed+f*100003+k*1009+j*733+r*313+sum(t*7**i for i,t in enumerate(anchors))+restart)
                        vv=np.linspace(0,1,n)[:,None]if r==1 else rng.normal(size=(n,r))*.5
                        free=[h for h in range(n)if h not in anchors];initv=vv[free].ravel()if restart==0 else rng.normal(size=len(free)*r)
                        theta=np.r_[np.zeros(4*(r+1)),initv];_,V,_=matrix(theta,n,r,anchors)
                        B=np.concatenate([A]+[A*V[X,l,None]for l in range(r)],axis=1);theta[:4*(r+1)]=np.linalg.lstsq(B,y-.5,rcond=None)[0]
                        fun=lambda p:pred_jac(p,A,X,n,r,anchors)[0]-y;jac=lambda p:pred_jac(p,A,X,n,r,anchors)[1]
                        try:
                            ls=least_squares(fun,theta,jac=jac,max_nfev=limit,ftol=1e-12,xtol=1e-12,gtol=1e-12);used=ls.nfev*per;work+=used;theta=ls.x
                            fp,F=pred_jac(theta,A,X,n,r,anchors);cp,CJ=pred_jac(theta,C,Z,n,r,anchors);dp,DJ=pred_jac(theta,D,Q,n,r,anchors)
                            fo,_,fe=tests(fp,y);co,_,ce=tests(cp,q);fr,fc=robust(F,p);cr,cc=robust(CJ,p);dr,dc=robust(DJ,p)
                            ok=fo and co and fr and cr and dr and bool(np.isfinite(dp).all()and np.all((dp>=0)&(dp<=1)))
                            m=dict(family=f,pair=[k,j],rank=r,params=p,anchors=anchors,restart=restart,fit_max=fe,cal_max=ce,fit_condition=fc,cal_condition=cc,scope_condition=dc,local_only=True,ok=ok,work=used)
                            attempts.append(m)
                            if ok:good.append((p,ce,f,k,j,r,anchors,theta,m))
                        except (ValueError,np.linalg.LinAlgError,FloatingPointError):work+=limit*per
    if not good:return None,dict(state='no target fit/cal local Jacobian pair competitor',eligible=eligible,work=work,attempts=attempts,wall_ms=(perf_counter()-t)*1000,global_identifiability=False)
    p,_,f,k,j,r,anchors,theta,m=min(good,key=lambda a:a[:7]);G=base_design(lib,f,v);pred,J=pred_jac(theta,G,cat(v,k,j),SHAPE[k]*SHAPE[j],r,anchors)
    go,_,ge=tests(pred,w);gr,gc=robust(J,p);gs,sm=support(v,0,pair_code(k,j),32);ok=go and gr and gs and len(v)>=max(12,p)
    record=dict(state='guard-qualified local-only pair diagnostic'if ok else'independent guard refused',selected=m,guard_max=ge,guard_condition=gc,guard_support=sm,eligible=eligible,work=work,attempts=attempts,wall_ms=(perf_counter()-t)*1000,global_identifiability=False)
    return (f,k,j,r,anchors,theta)if ok else None,record
def held_diagnostic(candidate,mem,w,q,lib,tape,guard):
    if candidate is None:return dict(near_exact=0,wrong=0,refused=sum(slot(s.cell)==0 for s in w.held))
    f,k,j,r,anchors,theta=candidate;out={'near_exact':0,'wrong':0,'refused':0};owner=mem.owner;assert mem.current()and mem.content_current()
    training=(tape,guard)+tuple(lib.source_tapes(f))
    for ix,s in enumerate(w.held):
        if slot(s.cell)!=0:continue
        req=request(s);a=route(owner,req.first);b=route(owner,req.second);rec=recover(mem,req.second)
        if a is None or b is None or not same(a.after,b.before)or rec is None or 8 not in rec[0]or any(set(a.groups+b.groups).intersection(t._groups)for t in training):out['refused']+=1;continue
        cell=np.asarray([coordinates(a.row,b.row,req.target,owner.roles)]);A=base_design(lib,f,cell);alpha=pred_jac(theta,A,cat(cell,k,j),SHAPE[k]*SHAPE[j],r,anchors)[0][0]
        if not 0<=alpha<=1:out['refused']+=1;continue
        val=np.asarray(rec[0][8][1]);p=(1-alpha)*val+alpha*np.roll(val,1);out['near_exact'if np.max(np.abs(p-q[ix]))<1e-6 else'wrong']+=1
    return out

"""Direct-first actual finite operator compression. The low-rank factor is
only a compact representation; output validity follows from independently
spanned actual measurement constraints, never a latent rank assumption.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from time import perf_counter
import numpy as np
import math
from struct import unpack,pack
from ..purple_hkb_deep_law_jan01.models import SHAPE,WORK_CAP
from ..purple_hkb_mixed_transfer_jan01.gate import EPS
from ..purple_hkb_continuous_interaction_jan01.model import PAIR_AXES,pair_code,axes_of,support,tests
from ..purple_hkb_continuous_adapter_jan01.learned_control import matrix,pred_jac
from ..purple_hkb_boolean_route_jan01.lookup import design
from ..purple_hkb_scope_identifiability_jan01.scope import structural_upper,certify_rows
from ..purple_hkb_triple_route_jan01.routes import all_cells
from ..purple_hkb_hybrid_output_bound_jan01.proof import dual_bound
from ..purple_hkb_packed_domains_jan01.domains import slots
FULL=255

def cat(x,axis):a,b=axes_of(axis);return x[:,a]*SHAPE[b]+x[:,b]
def categories(axis):a,b=axes_of(axis);return SHAPE[a]*SHAPE[b]
def params(n,r):return 4*n if r==FULL else 4*(r+1)+r*(n-r-1)
@dataclass(frozen=True,slots=True)
class Candidate:
    fam:int
    axis:int
    rank:int
    anchors:tuple
    blob:bytes
    fit_eps:float
    precision:int=8
    def theta(self):
        if self.precision:return np.frombuffer(self.blob,dtype='<f8'if self.precision==8 else'<f4').astype(np.float64,copy=False)
        n=params(categories(self.axis),self.rank);bits=self.blob[0];scale=unpack('<f',self.blob[1:5])[0];raw=int.from_bytes(self.blob[5:],'little');mask=(1<<bits)-1;sign=1<<(bits-1);v=[(raw>>(i*bits))&mask for i in range(n)]
        return np.asarray([a-(1<<bits)if a&sign else a for a in v],dtype=float)*scale
    def count(self):return params(categories(self.axis),self.rank)
    def coefficients(self):
        n=categories(self.axis)
        if self.rank==FULL:return self.theta().reshape(n,4)
        B,V,_=matrix(self.theta(),n,self.rank,self.anchors);return B[0]+V@B[1:]
def packed_fixed(c,bits):
    v=c.theta()
    if not (isinstance(bits,int) and 18<=bits<=23 and len(v)==c.count() and np.isfinite(v).all()):raise ValueError("invalid fixed-point coefficient or encoding")
    limit=(1<<(bits-1))-1;scale=np.float32(max(float(np.max(abs(v))),1e-20)/limit);scale=np.nextafter(scale,np.float32(np.inf))
    if not np.isfinite(scale) or scale<=0:raise ValueError("invalid fixed-point scale")
    q=np.rint(v/float(scale))
    if not np.isfinite(q).all() or np.max(abs(q))>limit:raise ValueError("fixed-point coefficient overflow")
    q=q.astype(np.int64)
    raw=sum((int(a)&((1<<bits)-1))<<(i*bits)for i,a in enumerate(q));blob=bytes((bits,))+pack('<f',scale)+raw.to_bytes((len(q)*bits+7)//8,'little');return Candidate(c.fam,c.axis,c.rank,c.anchors,blob,c.fit_eps,0)
def predict(lib,c,x):
    x=np.asarray(x,dtype=int).reshape(-1,6);return .5+np.sum(design(lib,c.fam,x)*c.coefficients()[cat(x,c.axis)],axis=1)

def minimax(A,y,beta,eps):
    """Strong actual-fit-only direct baseline; least squares first, optional
    L∞ LP if its max residual exceeds the declared tolerance. Always check
    actual residual; LP status alone never authorizes anything."""
    err=float(np.max(abs(A@beta-y)))
    if err<=eps:return beta,err,False
    try:from scipy.optimize import linprog
    except ImportError:return beta,err,False
    n=len(A);M=np.vstack((np.column_stack((A,-np.ones(n))),np.column_stack((-A,-np.ones(n)))));res=(y-A@beta)/eps;rhs=np.r_[res,-res]
    try:
        q=linprog(np.r_[np.zeros(A.shape[1]),1.],A_ub=M,b_ub=rhs,bounds=[(None,None)]*A.shape[1]+[(0,None)],method='highs',options={'time_limit':.25,'maxiter':1000})
        if q.success and np.isfinite(q.x).all():
            v=beta+eps*q.x[:-1];e=float(np.max(abs(A@v-y)))
            if e<err:return v,e,True
    except (ValueError,np.linalg.LinAlgError):pass
    return beta,err,False

def direct_fit(lib,fam,axis,x,y,cx,cy,eps):
    t=perf_counter();n=categories(axis);Dcells=all_cells(0);A=design(lib,fam,x);C=design(lib,fam,cx);D=design(lib,fam,Dcells);z=cat(x,axis);cz=cat(cx,axis);dz=cat(Dcells,axis);base=dict(family=fam,axis=axis,pair=axes_of(axis),categories=n,fit=len(x),cal=len(cx),fit_eps=eps);records=[];coef=[];work=0
    fs,sm=support(x,0,axis,32,True);cs,cm=support(cx,0,axis,32)
    if not(fs and cs)or len(x)<4*n or len(cx)<4*n:return None,{**base,'reason':'insufficient direct category fit/cal support','fit_support':sm,'cal_support':cm,'work':0}
    for k in range(n):
        ix=z==k;di=dz==k;ci=cz==k;upper=structural_upper(lib,fam,Dcells[di]);basis,fitspan=certify_rows(D[di],A[ix],upper);_,calspan=certify_rows(D[di],C[ci],upper);work+=int((len(A[ix])+len(C[ci])+2*len(D[di]))*48)
        if basis is None or not calspan['ok']:return None,{**base,'reason':'direct category rowspace insufficient; no mixed partial extrapolation','category':k,'fit_span':fitspan,'cal_span':calspan,'work':work,'previous':records}
        X=A[ix]@basis.T;Z=C[ci]@basis.T
        # Necessary joint observed SSE lower bound under two declared
        # tolerance scales; only rejection, never used for coefficient fit.
        J=np.vstack((X/eps,Z/EPS));Y=np.r_[(y[ix]-.5)/eps,(cy[ci]-.5)/EPS];jv=np.linalg.lstsq(J,Y,rcond=None)[0];res=J@jv-Y;sse=float(res@res);limit=len(Y)*1.0001+1e-8
        if sse>limit:return None,{**base,'reason':'necessary joint fit/cal SSE lower bound','category':k,'joint_sse':sse,'joint_limit':limit,'work':work,'previous':records}
        v=np.linalg.lstsq(X,y[ix]-.5,rcond=None)[0];v,err,used=minimax(X,y[ix]-.5,v,eps);coef.append(basis.T@v);records.append(dict(category=k,fit_span=fitspan,cal_span=calspan,fit_max=err,minimax=used))
    beta=np.asarray(coef);c=Candidate(fam,axis,FULL,(),beta.astype('<f8').tobytes(),eps)
    # Direct fit is metadata/function proposal only; candidate-specific
    # cal/guard and proved finite-output envelope happen later. A missed
    # declared max tolerance is not claimed mathematically impossible.
    return (beta,A,C,D,z,cz,dz,Dcells),{**base,'reason':None,'work':work,'records':records,'direct_fit_max':float(np.max(abs(predict(lib,c,x)-y))),'direct_cal_max':float(np.max(abs(predict(lib,c,cx)-cy))),'wall_ms':(perf_counter()-t)*1000}

def svd_compress(beta,r):
    """Gauge-fixed affine matrix compression. No label except actual direct
    LS estimates. Rank is storage format only, no global truth claim."""
    n=len(beta);mean=beta.mean(0);U,s,V=np.linalg.svd(beta-mean,full_matrices=False)
    if len(s)<r or s[0]<=1e-14 or s[r-1]/s[0]<1e-6:return None,dict(reason='degenerate compression rank',singular=list(map(float,s)))
    z=U[:,:r]*s[:r];approx=mean+z@V[:r];best=None
    for a in combinations(range(n),r+1):
        M=(z[list(a[1:])]-z[a[0]]).T;score=abs(float(np.linalg.det(M)))
        if best is None or score>best[0]:best=(score,a,M)
    score,anchors,M=best
    if not score or np.linalg.cond(M)>1e4:return None,dict(reason='unstable compression gauge')
    free=[j for j in range(n)if j not in anchors];B=approx[anchors[0]];dirs=approx[list(anchors[1:])]-B;lat=np.asarray([np.linalg.solve(M,z[j]-z[anchors[0]])for j in free]).ravel();theta=np.r_[B,dirs.ravel(),lat]
    return (anchors,theta),dict(reason=None,singular=list(map(float,s)),approx_max=float(np.max(abs(approx-beta))),gauge_condition=float(np.linalg.cond(M)))

def compressed(lib,fam,axis,r,data,x,y,cx,cy,eps,work_cap):
    beta,A,C,D,z,cz,dz,cells=data;n=len(beta);t=perf_counter();p=params(n,r);base=dict(rank=r,params=p,fit_eps=eps)
    if r==FULL:return Candidate(fam,axis,r,(),beta.astype('<f8').tobytes(),eps),{**base,'work':0,'reason':None,'refined':False}
    q,sm=svd_compress(beta,r)
    if q is None:return None,{**base,'work':0,**sm}
    anchors,theta=q;c=Candidate(fam,axis,r,anchors,theta.astype('<f8').tobytes(),eps);old=float(np.max(abs(predict(lib,c,x)-y)));steps=0;work=0;new=old
    # Refine only on actual fit rows; independent calibration may choose a
    # candidate class but cannot change coefficient fit. Bound optimization
    # is separate actual-evidence proof, never latent rank identification.
    per=max(1,len(x)*p*p);limit=min(100,max(0,work_cap//per))
    if old>eps and limit>=5:
        try:from scipy.optimize import least_squares
        except ImportError:least_squares=None
        if least_squares:
            fun=lambda t:(pred_jac(t,A,z,n,r,anchors)[0]-y)/eps;jac=lambda t:pred_jac(t,A,z,n,r,anchors)[1]/eps
            try:
                ls=least_squares(fun,theta,jac=jac,max_nfev=limit,ftol=1e-13,xtol=1e-13,gtol=1e-13);steps=int(ls.nfev);work=steps*per;e=float(np.max(abs(fun(ls.x))))*eps
                if e<old:c=Candidate(fam,axis,r,anchors,ls.x.astype('<f8').tobytes(),eps);new=e
            except (ValueError,np.linalg.LinAlgError,FloatingPointError):work=limit*per
    return c,{**base,'reason':None,'initial_fit_max':old,'refined_fit_max':new,'refine_steps':steps,'refined':new<old,'work':work,'svd':sm,'wall_ms':(perf_counter()-t)*1000}

def prove(lib,c,data,x,y,cx,cy,eps,lp=False):
    t=perf_counter();beta,A,C,D,z,cz,dz,cells=data;coef=c.coefficients();n=len(coef);f,_,fe=tests(predict(lib,c,x),y);g,_,ce=tests(predict(lib,c,cx),cy);whole=predict(lib,c,cells);legal=bool(np.all((whole>=0)&(whole<=1)));base=dict(fit_max=fe,cal_max=ce,fit_eps=eps,params=c.count(),precision=c.precision,packed_bits=c.blob[0]if c.precision==0 else None,rank=c.rank,proof='actual finite category output bound; rank compression only')
    if not(f and g and legal)or fe>eps:return False,{**base,'reason':'declared fit/cal tolerance or mixture refusal','global_accepted':False}
    records=[];worst=0.
    for k in range(n):
        ix=z==k;di=dz==k;upper=structural_upper(lib,c.fam,cells[di]);q,m=dual_bound(A[ix],y[ix]-.5,coef[k],D[di],upper,eps,lp);v=float(q.max())if q is not None else float('inf');worst=max(worst,v);records.append(dict(category=k,bound=v,measurement=m))
    ok=worst<=EPS
    return bool(ok),{**base,'reason':None if ok else'actual finite output uncertainty exceeds EPS','global_accepted':bool(ok),'bound':worst,'categories':records,'wall_ms':(perf_counter()-t)*1000}

def guard(lib,c,x,y):
    cells=all_cells(0);n=categories(c.axis);ok,s= support(x,0,c.axis,32);base=dict(guard=len(x),support=s)
    if not ok or len(x)<4*n:return False,{**base,'reason':'independent pair joint/rowspace support insufficient'}
    D=design(lib,c.fam,cells);A=design(lib,c.fam,x);dz=cat(cells,c.axis);z=cat(x,c.axis);records=[]
    for k in range(n):
        di=dz==k;ix=z==k;_,m=certify_rows(D[di],A[ix],structural_upper(lib,c.fam,cells[di]));records.append(m)
    f,ma,fe=tests(predict(lib,c,x),y);ok=f and all(m['ok']for m in records);return bool(ok),{**base,'guard_max':fe,'guard_mae':ma,'spans':records,'reason':None if ok else'independent pair actual guard mismatch/span'}

def search(lib,x,y,cx,cy,eps,rank_mode='compressed',lp=False,work_cap=WORK_CAP):
    t=perf_counter();eligible=[];diagnostic=[];attempts={};work=0
    for fam in range(lib.n):
        for a,b in PAIR_AXES:
            if work>=work_cap:break
            axis=pair_code(a,b);data,m=direct_fit(lib,fam,axis,x,y,cx,cy,eps);work+=m['work'];key=f'{fam}:{a}:{b}';attempts[key]={'direct':m,'models':{}}
            if data is None:continue
            for r in ((FULL,)if rank_mode=='full'else(1,2)):
                if work>=work_cap:break
                c,f=compressed(lib,fam,axis,r,data,x,y,cx,cy,eps,work_cap-work);work+=f['work'];attempts[key]['models'][str(r)]={'compression':f}
                if c is None:continue
                proved=False;proved32=False
                q32=Candidate(c.fam,c.axis,c.rank,c.anchors,c.theta().astype('<f4').tobytes(),c.fit_eps,4)
                variants=tuple(packed_fixed(c,bits)for bits in range(18,24))+(q32,c)if rank_mode=='full'else(q32,c)
                for cc in variants:
                    ok,q=prove(lib,cc,data,x,y,cx,cy,eps,lp);attempts[key]['models'][str(r)][f'proof_fp{cc.precision*8}'if cc.precision else f'proof_fixed{cc.blob[0]}']=q
                    if q.get('fit_max')is not None and q.get('cal_max')is not None and q['fit_max']<=EPS and q['cal_max']<=EPS:
                        v=(len(cc.blob),q['cal_max'],fam,axis,r,cc,m,q);diagnostic.append(v)
                        if ok:eligible.append(v);proved=True;proved32=proved32 or cc.precision==4
                # Smallest rank proved for this pair; both byte precisions
                # tested on actual data, no guard/held selection.
                if proved32 or proved and r==FULL:break
    return eligible,diagnostic,dict(attempts=attempts,work=work,work_cap=work_cap,wall_ms=(perf_counter()-t)*1000)

def certificate(lib,c,bound,lp,tape,guard_tape):
    h=sha256(b'purple-direct-pair-compression-v1'+lib.prior_digest(c.fam)+bytes((c.axis,c.rank,c.precision,*c.anchors,int(lp)))+np.asarray([c.fit_eps,bound],dtype='<f8').tobytes()+c.blob);td,_=tape.arrays(8);gd,_=guard_tape.arrays(8)
    for x,y in (td['fit'],td['validate'],gd['validate']):
        m=slots(x)==0;x=x[m];y=y[m]
        for v in (x.astype('<u1').tobytes(),y.astype('<f8').tobytes(),design(lib,c.fam,x).astype('<f8').tobytes()):h.update(len(v).to_bytes(8,'little'));h.update(v)
    cells=all_cells(0);h.update(cells.astype('<u1').tobytes());h.update(predict(lib,c,cells).astype('<f8').tobytes());return h.digest()

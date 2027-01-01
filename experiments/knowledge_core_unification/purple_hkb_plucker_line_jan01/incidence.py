"""Global affine rank-one coefficient line incidence certificate.

Given category-specific actual fit equations A_z beta_z ≈ y_z and
homogeneous L_z=[A_z,-y_z], a feasible projective line intersects
ker(L_z) iff its unit Plücker bivector P obeys (Λ² L_z)P=0 in exact
arithmetic. With observed bounded residual eps, an explicit upper residual
bound gives a global line-subspace radius, then finite chart/output bounds.
This is a numerical certificate conditional on pinned source design,
declared observation tolerance and IEEE calculation slack; no universal
rank inference or native runtime.
"""
from itertools import combinations
from dataclasses import dataclass
from time import perf_counter
import math
import numpy as np
from ..purple_hkb_deep_law_jan01.models import SHAPE
from ..purple_hkb_mixed_transfer_jan01.gate import EPS
from ..purple_hkb_boolean_route_jan01.lookup import design as base_design
from ..purple_hkb_triple_route_jan01.routes import all_cells,WHOLE
from ..purple_hkb_continuous_adapter_jan01.model import support,tests
from ..purple_hkb_continuous_adapter_jan01.learned_control import matrix,pred_jac

PAIRS=tuple(combinations(range(5),2));FIT_EPS=5e-8;TIGHT_EPS=1e-8
GAP=1e-4;CHART=1e-3;MAX_DECOMP=1e-3;MAX_ETA=.01
AXES=(2,3,4)
def wedge(a,b):return np.array([a[i]*b[j]-a[j]*b[i]for i,j in PAIRS],dtype=float)
def orient(p):
    p=np.asarray(p,dtype=float);p=p/np.linalg.norm(p)
    return p if p[int(np.argmax(np.abs(p)))]>=0 else-p
def align(p,ref):return p if float(p@ref)>=0 else-p
def skew(p):
    m=np.zeros((5,5))
    for k,(i,j)in enumerate(PAIRS):m[i,j]=p[k];m[j,i]=-p[k]
    return m
def unit_line(U):
    q,_=np.linalg.qr(U);return q[:,:2]
def line_from_theta(theta,n,anchors):
    B,V,_=matrix(theta,n,1,anchors);u=np.r_[B[0],1.];v=np.r_[B[1],0.]
    if np.linalg.norm(v)<=1e-10:raise ValueError('degenerate affine line')
    return unit_line(np.column_stack((u,v)))
def chart(U):
    last=U[-1];l=float(np.linalg.norm(last))
    if l<CHART:raise ValueError('line has no stable finite chart')
    base=U@(last/(l*l));d=U@np.array([-last[1],last[0]])/l
    return base[:4],d[:4],l

def system(A,y,z,n,eps):
    """Residual bound: normalized homogeneous x=(beta,1)/||x|| on
    any feasible unit line has ||L_z x||≤sqrt(m)eps/||L_z|| after
    scaling. For orthonormal complementary line vector u, wedge norm
    ≤||L_z x||·||L_z u||≤sqrt(m)eps/||L_z||. Concatenate category
    bounds. Uses only fit constraints, never cal/guard labels."""
    rows=[];bounds=[];delta2=0.;counts=[]
    for k in range(n):
        X=A[z==k];Y=y[z==k]-.5;counts.append(len(X))
        if not len(X):return None,None,counts,None
        L=np.column_stack((X,-Y));scale=float(np.linalg.norm(L,2))
        if not np.isfinite(scale)or scale<=0:return None,None,counts,None
        L=L/scale
        pairs=list(combinations(range(len(L)),2))
        if pairs:
            rows.extend(wedge(L[i],L[j])for i,j in pairs)
            # Componentwise determinant bound, valid for every feasible
            # normalized line, using |h_i·x|<=eps/scale.
            bounds.extend((eps/scale)*(np.linalg.norm(L[i])+np.linalg.norm(L[j]))for i,j in pairs)
            delta2+=len(L)*(eps/scale)**2
    C=np.asarray(rows,dtype=float).reshape(-1,10);delta=math.sqrt(delta2)
    # Explicit conservative arithmetic slack for these small double matrices,
    # not a substitute for interval arithmetic on arbitrary ill-conditioned
    # systems. All ill-conditioned cases refuse.
    slack=64*np.finfo(float).eps*max(1.,float(np.linalg.norm(C)))
    return C,delta+slack,counts,np.asarray(bounds)+slack

def kernel(A,y,z,n,eps):
    C,delta,counts,row_bounds=system(A,y,z,n,eps)
    m=dict(counts=counts,fit_eps=eps,noise_incidence_bound=delta)
    if C is None or len(C)<9:return None,{**m,'reason':'insufficient incidence equations','robust_kernel_dim1':False}
    left,s,V=np.linalg.svd(C,full_matrices=True);s0=float(s[0]);s9=float(s[8]);s10=float(s[9])if len(s)>9 else 0.
    m.update(incidence_rows=len(C),singular=list(map(float,s)),sigma9=s9,sigma10=s10,kernel_condition=s9/s0 if s0 else 0.)
    if not s0 or s9/s0<GAP:return None,{**m,'reason':'no robust one-dimensional incidence kernel','robust_kernel_dim1':False}
    if s10>delta:return None,{**m,'reason':'no line within declared fit noise incidence bound','robust_kernel_dim1':False}
    p=orient(V[-1]);rho=min(1.,delta/s9)
    # Every feasible unit bivector's perpendicular component to the
    # smallest right singular vector is <=delta/sigma9. Sign-aligned
    # Euclidean distance <=sqrt(2)*rho.
    radius=math.sqrt(2.)*rho
    U,sv,_=np.linalg.svd(skew(p));U=U[:,:2];q=align(orient(wedge(U[:,0],U[:,1])),p)
    decomp=float(np.linalg.norm(q-p))
    m.update(kernel_radius=radius,decomp_error=decomp,skew_singular=list(map(float,sv)))
    if decomp>MAX_DECOMP or decomp>2*radius+1e-10:return None,{**m,'reason':'incidence kernel not robustly decomposable rank2','robust_kernel_dim1':False}
    try:b,d,l=chart(U)
    except ValueError:return None,{**m,'reason':'line chart unstable','robust_kernel_dim1':False}
    return (p,U,delta,s9,radius,b,d,l,V[:9],s[:9],left[:,:9],row_bounds,C@p),{**m,'reason':None,'robust_kernel_dim1':True,'chart':l}

def initial_theta(A,y,z,n,b,d):
    vals=[]
    for j in range(n):
        X=A[z==j];Y=y[z==j]-.5;Ad=X@d;scale=float(np.linalg.norm(Ad))
        if scale<CHART*max(1e-12,float(np.linalg.norm(X,2))):raise ValueError('nonunique category chart intersection')
        vals.append(float(Ad@(Y-X@b)/(Ad@Ad)))
    lo,hi=int(np.argmin(vals)),int(np.argmax(vals));span=vals[hi]-vals[lo]
    if span<=1e-9:raise ValueError('coincident category line points')
    anchors=(lo,hi);free=[j for j in range(n)if j not in anchors]
    theta=np.r_[b+vals[lo]*d,span*d,[(vals[j]-vals[lo])/span for j in free]]
    return anchors,theta

def refine(A,y,z,n,anchors,theta):
    """Fit-only local numerical refinement of a globally bounded proposal.
    Proof never inferred from optimizer convergence."""
    try:from scipy.optimize import least_squares
    except ImportError:return theta,0
    fun=lambda p:pred_jac(p,A,z,n,1,anchors)[0]-y;jac=lambda p:pred_jac(p,A,z,n,1,anchors)[1]
    try:
        ls=least_squares(fun,theta,jac=jac,max_nfev=150,ftol=1e-13,xtol=1e-13,gtol=1e-13)
        if np.max(np.abs(fun(ls.x)))<=np.max(np.abs(fun(theta)))+1e-14:return ls.x,int(ls.nfev)
        return theta,int(ls.nfev)
    except (ValueError,np.linalg.LinAlgError,FloatingPointError):return theta,0

def directional_category(X,Y,D,beta,eps,K,direction,dual=True):
    """Tighter directional proof using incidence pseudoinverse and rational
    line/hyperplane intersection. Sign-align feasible unit P, divide by
    c=<P,p_min> >=sqrt(1-rho²); ratio cancels c. For any linear functional l,
    |l·(P/c-p_min)| <=delta/c_min * ||(V_perp l)/sigma||. For each measurement
    h=(Arow,-y), M(P)h is line's intersection with h; nonzero homogeneous
    denominator certifies unique finite chart. Bound each allowed output
    rationally and add eps/|h·direction| for actual noisy feasible point.
    Choose tightest bound across actual fit rows, never held.
    """
    p,_,delta,s9,radius,*_=K;V,s,L,row_bounds,cp=K[8],K[9],K[10],K[11],K[12];rho=delta/s9
    if rho>=1:return None,dict(reason='incidence directional radius')
    cmin=math.sqrt(max(0.,1-rho*rho));scale=delta/cmin;E=np.array([0.,0.,0.,0.,1.])
    best=np.full(len(D),np.inf);valid=0;min_den=float('inf')
    def directional(l):
        a=(V@l)/s;global_bound=scale*float(np.linalg.norm(a))
        # Dual weights represent the same functional on the robust
        # incidence complement. Componentwise row determinant constraints
        # give an additional valid bound; take min with global l2.
        w=L@a;component=abs(float(w@cp))+float(np.abs(w)@row_bounds)/cmin
        return min(global_bound,component+1e-14)if dual else global_bound
    H=np.column_stack((X,-Y));measurements=list(H)
    # Any l1-normalized linear combination of observed rows still has
    # absolute affine residual <=eps. Directional and pair combinations
    # can improve finite denominator/certificate, no held outcome.
    d0=X@direction
    if dual:
        if np.sum(abs(d0))>0:measurements.append((d0/np.sum(abs(d0)))@H)
        for i,j in combinations(range(len(H)),2):
            measurements.extend(((H[i]+H[j])*.5,(H[i]-H[j])*.5))
    for h in measurements:
        den_l=wedge(E,h);den=float(den_l@p);bd=directional(den_l);low=abs(den)-bd
        if low<=GAP*max(1e-12,float(np.linalg.norm(h))):continue
        valid+=1;min_den=min(min_den,low)
        for j,d in enumerate(D):
            l=wedge(np.r_[d,0.],h);num=float(l@p);bn=directional(l);center=num/den
            ratio=(bn+abs(center)*bd)/low
            # e5·M(P)h = chart_norm * h·unit_affine_direction;
            # chart_norm<=1, hence |h·d| >= cmin*low.
            residual=eps*float(np.linalg.norm(d))/(cmin*low)
            bound=abs(center-float(d@beta))+ratio+residual
            best[j]=min(best[j],bound)
    if not valid or not np.isfinite(best).all():return None,dict(reason='no globally robust finite measurement intersection')
    return best,dict(valid_measurements=valid,min_denominator_lower=min_den,directional_output_bound=float(best.max()))

def chart_and_bound(A,y,z,D,dz,n,eps,theta,anchors,K,dual=True):
    """Two conservative global uncertainty bounds, using the tighter one.
    Stack B=[A_z;N_4^T] self-bounded coefficient uncertainty from all
    feasible line-subspace radius; directional Plücker intersection uses
    actual fit rows and singular directions directly. Neither depends on
    held outcomes or local optimizer convergence."""
    p,_,delta,s9,radius,*_=K;U=line_from_theta(theta,n,anchors);ph=align(orient(wedge(U[:,0],U[:,1])),p)
    distance=float(np.linalg.norm(ph-p));eta=radius+distance+64*np.finfo(float).eps
    b,d,l=chart(U);N=np.linalg.svd(U.T,full_matrices=True)[2][2:].T
    if eta>MAX_ETA or l<=eta+CHART:return None,dict(reason='global line chart/radius uncertainty',eta=eta,chart=l,candidate_kernel_distance=distance)
    B0,V,_=matrix(theta,n,1,anchors);coeff=B0[0]+V@B0[1:]
    metrics=[];worst=0.
    for j in range(n):
        X=A[z==j];Y=y[z==j]-.5;beta=coeff[j];h=np.r_[beta,1.];d0=D[dz==j]
        obsnorm=float(np.linalg.norm(X,2));ld=float(np.linalg.norm(X@d))
        lower=ld-2*obsnorm*eta*(1+1/l)
        # Directional denominator lower bound explicitly proves all feasible
        # nearby lines have unique finite observed intersection, even if a
        # coarse generic direction perturbation bound is pessimistic.
        direct,dm=directional_category(X,Y,d0,beta,eps,K,d,dual)
        if direct is None:return None,dict(reason=dm['reason'],eta=eta,chart=l,category=j,line_observability=ld,line_observability_lower=lower)
        best=direct.copy();stackmax=None;T=None;den=None
        M=np.vstack((X,N[:4].T));s=np.linalg.svd(M,compute_uv=False)
        if len(s)>=4 and s[-1]/s[0]>=GAP:
            P=np.linalg.pinv(M,rcond=1e-12);Pa=P[:,:len(X)];Pn=P[:,len(X):];an=float(np.linalg.norm(Pa,2));nn=float(np.linalg.norm(Pn,2))
            rf=np.abs(X@beta-Y);rn=float(np.linalg.norm(N.T@h));obs=eps+rf;den=1-eta*nn
            if den>0:
                T=(an*float(np.linalg.norm(obs))+nn*(eta*float(np.linalg.norm(h))+rn))/den
                Wa=d0@Pa;Wn=d0@Pn;bounds=np.abs(Wa)@obs+np.linalg.norm(Wn,axis=1)*(eta*(np.linalg.norm(h)+T)+rn)
                stackmax=float(np.max(bounds));best=np.minimum(best,bounds)
        asmax=float(np.max(best));worst=max(worst,asmax)
        metrics.append(dict(category=j,line_observability=ld,line_observability_lower=lower,chart_condition=float(s[-1]/s[0])if len(s)>=4 and s[0]>0 else 0.,denominator=den,fit_residual=float(np.max(np.abs(X@beta-Y))),coefficient_bound=T,stacked_output_bound=stackmax,output_bound=asmax,**dm))
    return coeff,dict(reason=None,eta=eta,chart=l,candidate_kernel_distance=distance,global_output_bound=worst,category_bounds=metrics,uncertainty_ok=worst<=EPS)

@dataclass(frozen=True,slots=True)
class Candidate:
    fam:int
    axis:int
    anchors:tuple
    blob:bytes
    fit_eps:float
    def theta(self):return np.frombuffer(self.blob,dtype='<f8')
    def coefficients(self):
        B,V,_=matrix(self.theta(),SHAPE[self.axis],1,self.anchors);return B[0]+V@B[1:]

def predict(lib,cand,x):
    x=np.asarray(x,dtype=int).reshape(-1,6);A=base_design(lib,cand.fam,x);return .5+np.sum(A*cand.coefficients()[x[:,cand.axis]],axis=1)

def fit_candidate(lib,fam,i,axis,x,y,cx,cy,fit_eps=FIT_EPS,do_refine=True,dual=True):
    t=perf_counter();n=SHAPE[axis];cells=all_cells(i,WHOLE,0);base=dict(family=fam,axis=axis,fit=len(x),cal=len(cx),params=8+n-2,fit_eps=fit_eps)
    def done(candidate,global_ok,reason,**kw):return candidate,dict(**base,global_accepted=bool(global_ok),reason=reason,wall_ms=(perf_counter()-t)*1000,**kw)
    if not lib.current(fam):return done(None,False,'source prior stale')
    fs,_=support(x,i,axis,4,True);cs,cm=support(cx,i,axis,4)
    if len(x)<8+n-2 or len(cx)<12 or not fs or not cs:return done(None,False,'insufficient category fit/cal support',cal_support=cm)
    A=base_design(lib,fam,x);C=base_design(lib,fam,cx);D=base_design(lib,fam,cells)
    K,m=kernel(A,y,x[:,axis],n,fit_eps)
    if K is None:return done(None,False,m['reason'],incidence=m)
    try:anchors,theta=initial_theta(A,y,x[:,axis],n,K[5],K[6])
    except ValueError as e:return done(None,False,str(e),incidence=m)
    rawtheta=theta.copy();steps=0
    if do_refine:theta,steps=refine(A,y,x[:,axis],n,anchors,theta)
    cand=Candidate(fam,axis,tuple(anchors),np.asarray(theta,dtype='<f8').tobytes(),fit_eps)
    fp=predict(lib,cand,x);cp=predict(lib,cand,cx);dp=predict(lib,cand,cells)
    fo,_,fe=tests(fp,y);co,_,ce=tests(cp,cy)
    finite=bool(np.all(np.isfinite(dp))and np.all((dp>=0)&(dp<=1)))
    try:
        U=line_from_theta(cand.theta(),n,cand.anchors);_,direction,_=chart(U);cal_conditions=[]
        for j in range(n):
            M=C[cx[:,axis]==j];cal_conditions.append(float(np.linalg.norm(M@direction)/max(1e-12,np.linalg.norm(M,2))))
    except (ValueError,np.linalg.LinAlgError):cal_conditions=[0.]
    diag=fo and co and finite and min(cal_conditions)>=GAP
    if not diag:return done(None,False,'candidate observed fit/cal mismatch',incidence=m,fit_max=fe,cal_max=ce,refine_steps=steps,cal_chart_conditions=cal_conditions)
    try:coef,b=chart_and_bound(A,y,x[:,axis],D,cells[:,axis],n,fit_eps,theta,anchors,K,dual)
    except (ValueError,np.linalg.LinAlgError)as e:return done(cand,False,str(e),incidence=m,fit_max=fe,cal_max=ce,refine_steps=steps,cal_chart_conditions=cal_conditions,diagnostic=True)
    ok=coef is not None and fe<=fit_eps and b.get('uncertainty_ok',False)
    reason=None if ok else('candidate exceeds declared fit noise tolerance'if fe>fit_eps else b.get('reason')or'global categorical uncertainty exceeds strict EPS')
    return done(cand,ok,reason,incidence=m,bound=b,fit_max=fe,cal_max=ce,refine_steps=steps,cal_chart_conditions=cal_conditions,diagnostic=True)

def validate_guard(lib,cand,i,x,y):
    # Independent actual category/phase joint support and finite chart
    # sensitivity. No guard labels contribute to global line fit.
    ok,s=support(x,i,cand.axis,4);n=SHAPE[cand.axis]
    if len(x)<12 or not ok:return False,dict(reason='independent guard typed joint support',support=s)
    U=line_from_theta(cand.theta(),n,cand.anchors);_,d,_=chart(U);A=base_design(lib,cand.fam,x);conds=[]
    for j in range(n):
        X=A[x[:,cand.axis]==j];cond=float(np.linalg.norm(X@d)/max(1e-12,np.linalg.norm(X,2)));conds.append(cond)
    pred=predict(lib,cand,x);good,ma,e=tests(pred,y)
    return bool(good and min(conds)>=GAP),dict(guard=len(x),support=s,chart_conditions=conds,guard_mae=ma,guard_max=e,reason=None if good and min(conds)>=GAP else'independent guard mismatch/chart condition')

def certificate(lib,cand,bound,tape,guard_tape):
    """Exact current source fit/cal/guard constraint and operator bytes.
    Global incidence proof evaluated at trusted issuance, not silently
    accepted from arbitrary serialized/resealed record."""
    from hashlib import sha256
    from ..purple_hkb_packed_domains_jan01.domains import slots
    h=sha256(b'purple-projective-line-v1'+lib.prior_digest(cand.fam)+bytes((cand.axis,*cand.anchors)))
    h.update(np.asarray([cand.fit_eps,bound],dtype='<f8').tobytes());h.update(cand.blob)
    td,_=tape.arrays(8);gd,_=guard_tape.arrays(8)
    for x,y in (td['fit'],td['validate'],gd['validate']):
        m=slots(x)==0;x=x[m];y=y[m]
        for a in (x.astype('<u1').tobytes(),y.astype('<f8').tobytes(),base_design(lib,cand.fam,x).astype('<f8').tobytes()):
            h.update(len(a).to_bytes(8,'little'));h.update(a)
    out=predict(lib,cand,all_cells(0)).astype('<f8').tobytes();h.update(out)
    return h.digest()

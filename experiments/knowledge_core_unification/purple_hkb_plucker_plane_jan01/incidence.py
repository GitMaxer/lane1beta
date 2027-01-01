"""Global affine rank-two coefficient plane incidence certificate.

Given category-specific actual fit equations A_z beta_z ≈ y_z and
homogeneous L_z=[A_z,-y_z], a feasible projective plane intersects
ker(L_z) iff its unit Plücker trivector P obeys (Λ³ L_z)P=0 in exact
arithmetic. With observed bounded residual eps, an explicit upper residual
bound gives a global plane-subspace radius, then finite chart/output bounds.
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

from ..purple_hkb_plucker_line_jan01.incidence import PAIRS,wedge,skew,orient,align,FIT_EPS,TIGHT_EPS,GAP,CHART,MAX_DECOMP,MAX_ETA,AXES
TRIPLES=tuple(combinations(range(5),3));I,J,K=np.asarray(TRIPLES).T
def wedge3(a,b,c):
    return a[I]*(b[J]*c[K]-b[K]*c[J])-a[J]*(b[I]*c[K]-b[K]*c[I])+a[K]*(b[I]*c[J]-b[J]*c[I])
def dual3(p):
    q=np.zeros(10)
    for n,t in enumerate(TRIPLES):
        k=tuple(i for i in range(5)if i not in t);order=t+k
        sign=(-1)**sum(order[i]>order[j]for i in range(5)for j in range(i+1,5));q[PAIRS.index(k)]=sign*p[n]
    return q
def unit_plane(U):
    q,_=np.linalg.qr(U);return q[:,:3]
def plane_from_theta(theta,n,anchors):
    B,V,_=matrix(theta,n,2,anchors);d=B[1:].T;s=np.linalg.svd(d,compute_uv=False)
    if len(s)<2 or s[0]<=1e-10 or s[1]/s[0]<GAP:raise ValueError('degenerate affine plane')
    return unit_plane(np.column_stack((np.r_[B[0],1.],np.vstack((d,np.zeros((1,2)))))))
def chart(U):
    last=U[-1];l=float(np.linalg.norm(last))
    if l<CHART:raise ValueError('plane has no stable finite chart')
    base=U@(last/(l*l));dirs=U@np.linalg.svd(last.reshape(1,3),full_matrices=True)[2][1:].T
    return base[:4],dirs[:4],l

def system(A,y,z,n,eps):
    """Residual bound: normalized homogeneous x=(beta,1)/||x|| on
    any feasible unit plane has ||L_z x||≤sqrt(m)eps/||L_z|| after
    scaling. For two orthonormal complementary plane vectors u,v, wedge norm
    ≤||L_z x||·||L_z u||·||L_z v||≤sqrt(m)eps/||L_z||. Concatenate category
    bounds. Uses only fit constraints, never cal/guard labels."""
    rows=[];bounds=[];delta2=0.;counts=[]
    for k in range(n):
        X=A[z==k];Y=y[z==k]-.5;counts.append(len(X))
        if not len(X):return None,None,counts,None
        L=np.column_stack((X,-Y));scale=float(np.linalg.norm(L,2))
        if not np.isfinite(scale)or scale<=0:return None,None,counts,None
        L=L/scale
        triples=list(combinations(range(len(L)),3))
        if triples:
            rows.extend(wedge3(L[i],L[j],L[k])for i,j,k in triples)
            # Componentwise determinant bound, valid for every feasible
            # normalized plane, using |h_i·x|<=eps/scale.
            bounds.extend((eps/scale)*(np.linalg.norm(L[i])*np.linalg.norm(L[j])+np.linalg.norm(L[i])*np.linalg.norm(L[k])+np.linalg.norm(L[j])*np.linalg.norm(L[k]))for i,j,k in triples)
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
    left,s,V=np.linalg.svd(C,full_matrices=len(C)<10);s0=float(s[0]);s9=float(s[8]);s10=float(s[9])if len(s)>9 else 0.
    m.update(incidence_rows=len(C),singular=list(map(float,s)),sigma9=s9,sigma10=s10,kernel_condition=s9/s0 if s0 else 0.)
    if not s0 or s9/s0<GAP:return None,{**m,'reason':'no robust one-dimensional incidence kernel','robust_kernel_dim1':False}
    if s10>delta:return None,{**m,'reason':'no plane within declared fit noise incidence bound','robust_kernel_dim1':False}
    p=orient(V[-1]);rho=min(1.,delta/s9)
    # Every feasible unit trivector's perpendicular component to the
    # smallest right singular vector is <=delta/sigma9. Sign-aligned
    # Euclidean distance <=sqrt(2)*rho.
    radius=math.sqrt(2.)*rho
    N,sv,_=np.linalg.svd(skew(dual3(p)));N=N[:,:2];U=np.linalg.svd(N.T,full_matrices=True)[2][2:].T;q=align(orient(wedge3(U[:,0],U[:,1],U[:,2])),p)
    decomp=float(np.linalg.norm(q-p))
    m.update(kernel_radius=radius,decomp_error=decomp,skew_singular=list(map(float,sv)))
    if decomp>MAX_DECOMP or decomp>2*radius+1e-10:return None,{**m,'reason':'incidence dual kernel not robustly decomposable rank3','robust_kernel_dim1':False}
    try:b,d,l=chart(U)
    except ValueError:return None,{**m,'reason':'plane chart unstable','robust_kernel_dim1':False}
    return (p,U,delta,s9,radius,b,d,l,V[:9],s[:9],left[:,:9],row_bounds,C@p),{**m,'reason':None,'robust_kernel_dim1':True,'chart':l}

def initial_theta(A,y,z,n,b,d):
    vals=[]
    for j in range(n):
        X=A[z==j];Y=y[z==j]-.5;Ad=X@d;s=np.linalg.svd(Ad,compute_uv=False)
        if len(s)<2 or s[-1]<GAP*max(1e-12,float(np.linalg.norm(X,2))):raise ValueError('nonunique category plane intersection')
        vals.append(np.linalg.lstsq(Ad,Y-X@b,rcond=None)[0])
    best=None
    for a in combinations(range(n),3):
        M=np.column_stack((vals[a[1]]-vals[a[0]],vals[a[2]]-vals[a[0]]));area=abs(float(np.linalg.det(M)))
        if best is None or area>best[0]:best=(area,a,M)
    area,anchors,M=best
    if area<=1e-9:raise ValueError('coincident/collinear category plane points')
    free=[j for j in range(n)if j not in anchors];B=b+d@vals[anchors[0]];dirs=d@M
    theta=np.r_[B,dirs[:,0],dirs[:,1],np.concatenate([np.linalg.solve(M,vals[j]-vals[anchors[0]])for j in free])]
    return anchors,theta

def refine(A,y,z,n,anchors,theta):
    """Fit-only local numerical refinement of a globally bounded proposal.
    Proof never inferred from optimizer convergence."""
    try:from scipy.optimize import least_squares
    except ImportError:return theta,0
    fun=lambda p:pred_jac(p,A,z,n,2,anchors)[0]-y;jac=lambda p:pred_jac(p,A,z,n,2,anchors)[1]
    try:
        ls=least_squares(fun,theta,jac=jac,max_nfev=150,ftol=1e-13,xtol=1e-13,gtol=1e-13)
        if np.max(np.abs(fun(ls.x)))<=np.max(np.abs(fun(theta)))+1e-14:return ls.x,int(ls.nfev)
        return theta,int(ls.nfev)
    except (ValueError,np.linalg.LinAlgError,FloatingPointError):return theta,0

def directional_category(X,Y,D,beta,eps,K,direction,dual=True,vectorized=True):
    """Globally bounded rational intersection of a 3D homogeneous plane
    with two actual measurement hyperplanes. For unit feasible plane P,
    den=e5·ι_gι_h P equals chart_norm*det(two-row affine measurement
    matrix). Directional incidence uncertainty gives globally nonzero
    lower denominator. Thus smallest 2D chart singular value >= cmin*low
    / ||H2||. Actual residual norm≤sqrt2 eps, yielding output bound.
    """
    p,_,delta,s9,radius,*_=K;V,s,L,row_bounds,cp=K[8],K[9],K[10],K[11],K[12];rho=delta/s9
    if rho>=1:return None,dict(reason='incidence directional radius')
    cmin=math.sqrt(max(0.,1-rho*rho));scale=delta/cmin;E=np.array([0.,0.,0.,0.,1.])
    def directional(l):
        a=(V@l)/s;global_bound=scale*float(np.linalg.norm(a));w=L@a;component=abs(float(w@cp))+float(np.abs(w)@row_bounds)/cmin
        return min(global_bound,component+1e-14)if dual else global_bound
    H=np.column_stack((X,-Y));measurements=list(H)
    # l1-normalized observed row combinations along each affine direction
    # preserve each scalar residual bound. Add bounded deterministic pairs.
    Ad=X@direction
    if dual:
        for k in range(2):
            v=Ad[:,k]
            if np.sum(abs(v))>0:measurements.append((v/np.sum(abs(v)))@H)
        for i,j in combinations(range(len(H)),2):
            if len(measurements)>=32:break
            measurements.extend(((H[i]+H[j])*.5,(H[i]-H[j])*.5))
    anchors=[]
    for h,g in combinations(measurements,2):
        den_l=wedge3(E,h,g);den=float(den_l@p);bd=directional(den_l);low=abs(den)-bd
        norm=float(np.linalg.norm(np.stack((h[:4],g[:4])),2))
        if norm<=0 or low<=GAP*max(1e-12,float(np.linalg.norm(h)*np.linalg.norm(g))):continue
        anchors.append((low/norm,h,g,den,bd,low,norm))
    # Top valid finite-chart anchors on metadata/fit constraints only.
    # Dropping others can only loosen the upper bound.
    anchors.sort(key=lambda q:q[0],reverse=True);anchors=anchors[:64];best=np.full(len(D),np.inf)
    # Vectorize all allowed output functionals for each anchor pair.
    # Same linear wedge and directional bounds; conservative rounding
    # slack applied per bound. No fit or guard change.
    norms=np.linalg.norm(D,axis=1);target=D@beta;Dh=np.column_stack((D,np.zeros(len(D))))
    eye=np.eye(5)
    for _,h,g,den,bd,low,norm in anchors:
        if not vectorized:
            for j,d in enumerate(D):
                l=wedge3(np.r_[d,0.],h,g);center=float(l@p)/den;bn=directional(l)
                ratio=(bn+abs(center)*bd)/low;residual=math.sqrt(2.)*eps*norm*float(np.linalg.norm(d))/(cmin*low)
                best[j]=min(best[j],abs(center-float(d@beta))+ratio+residual+1e-14)
            continue
        T=np.asarray([wedge3(e,h,g)for e in eye]);ls=Dh@T;num=ls@p;center=num/den
        a=(ls@V.T)/s;global_b=scale*np.linalg.norm(a,axis=1)
        if dual:
            w=a@L.T;component=np.abs(w@cp)+np.abs(w)@row_bounds/cmin;bn=np.minimum(global_b,component+1e-14)
        else:bn=global_b
        ratio=(bn+np.abs(center)*bd)/low
        residual=math.sqrt(2.)*eps*norm*norms/(cmin*low)
        best=np.minimum(best,np.abs(center-target)+ratio+residual+1e-14)
    if not anchors or not np.isfinite(best).all():return None,dict(reason='no globally robust finite two-measurement intersection')
    return best,dict(valid_measurement_pairs=len(anchors),min_denominator_lower=min(q[5]for q in anchors),directional_output_bound=float(best.max()))

def chart_and_bound(A,y,z,D,dz,n,eps,theta,anchors,K,dual=True):
    """Two conservative global uncertainty bounds, using the tighter one.
    Stack B=[A_z;N_4^T] self-bounded coefficient uncertainty from all
    feasible plane-subspace radius; directional Plücker intersection uses
    actual fit rows and singular directions directly. Neither depends on
    held outcomes or local optimizer convergence."""
    p,_,delta,s9,radius,*_=K;U=plane_from_theta(theta,n,anchors);ph=align(orient(wedge3(U[:,0],U[:,1],U[:,2])),p)
    distance=float(np.linalg.norm(ph-p));eta=radius+distance+64*np.finfo(float).eps
    b,d,l=chart(U);N=np.linalg.svd(U.T,full_matrices=True)[2][3:].T
    if eta>MAX_ETA or l<=eta+CHART:return None,dict(reason='global plane chart/radius uncertainty',eta=eta,chart=l,candidate_kernel_distance=distance)
    B0,V,_=matrix(theta,n,2,anchors);coeff=B0[0]+V@B0[1:]
    metrics=[];worst=0.
    for j in range(n):
        X=A[z==j];Y=y[z==j]-.5;beta=coeff[j];h=np.r_[beta,1.];d0=D[dz==j]
        obsnorm=float(np.linalg.norm(X,2));ss=np.linalg.svd(X@d,compute_uv=False);ld=float(ss[-1])if len(ss)>=2 else 0.
        lower=ld-2*obsnorm*eta*(1+1/l)
        # Directional denominator lower bound explicitly proves all feasible
        # nearby lines have unique finite observed intersection, even if a
        # coarse generic direction perturbation bound is pessimistic.
        direct,dm=directional_category(X,Y,d0,beta,eps,K,d,dual)
        if direct is None:return None,dict(reason=dm['reason'],eta=eta,chart=l,category=j,plane_chart_observability=ld,coarse_plane_chart_diagnostic=lower)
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
        metrics.append(dict(category=j,plane_chart_observability=ld,coarse_plane_chart_diagnostic=lower,chart_condition=float(s[-1]/s[0])if len(s)>=4 and s[0]>0 else 0.,denominator=den,fit_residual=float(np.max(np.abs(X@beta-Y))),coefficient_bound=T,stacked_output_bound=stackmax,output_bound=asmax,**dm))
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
        B,V,_=matrix(self.theta(),SHAPE[self.axis],2,self.anchors);return B[0]+V@B[1:]

def predict(lib,cand,x):
    x=np.asarray(x,dtype=int).reshape(-1,6);A=base_design(lib,cand.fam,x);return .5+np.sum(A*cand.coefficients()[x[:,cand.axis]],axis=1)

def fit_candidate(lib,fam,i,axis,x,y,cx,cy,fit_eps=FIT_EPS,do_refine=True,dual=True):
    t=perf_counter();n=SHAPE[axis];cells=all_cells(i,WHOLE,0);base=dict(family=fam,axis=axis,fit=len(x),cal=len(cx),params=12+2*(n-3),fit_eps=fit_eps)
    def done(candidate,global_ok,reason,**kw):return candidate,dict(**base,global_accepted=bool(global_ok),reason=reason,wall_ms=(perf_counter()-t)*1000,**kw)
    if not lib.current(fam):return done(None,False,'source prior stale')
    fs,_=support(x,i,axis,4,True);cs,cm=support(cx,i,axis,4)
    if len(x)<12+2*(n-3) or len(cx)<12 or not fs or not cs:return done(None,False,'insufficient category fit/cal support',cal_support=cm)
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
        U=plane_from_theta(cand.theta(),n,cand.anchors);_,direction,_=chart(U);cal_conditions=[]
        for j in range(n):
            M=C[cx[:,axis]==j];ss=np.linalg.svd(M@direction,compute_uv=False);cal_conditions.append(float(ss[-1]/max(1e-12,np.linalg.norm(M,2)))if len(ss)>=2 else 0.)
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
    # sensitivity. No guard labels contribute to global plane fit.
    ok,s=support(x,i,cand.axis,4);n=SHAPE[cand.axis]
    if len(x)<12 or not ok:return False,dict(reason='independent guard typed joint support',support=s)
    U=plane_from_theta(cand.theta(),n,cand.anchors);_,d,_=chart(U);A=base_design(lib,cand.fam,x);conds=[]
    for j in range(n):
        X=A[x[:,cand.axis]==j];ss=np.linalg.svd(X@d,compute_uv=False);cond=float(ss[-1]/max(1e-12,np.linalg.norm(X,2)))if len(ss)>=2 else 0.;conds.append(cond)
    pred=predict(lib,cand,x);good,ma,e=tests(pred,y)
    return bool(good and min(conds)>=GAP),dict(guard=len(x),support=s,chart_conditions=conds,guard_mae=ma,guard_max=e,reason=None if good and min(conds)>=GAP else'independent guard mismatch/chart condition')

def certificate(lib,cand,bound,tape,guard_tape):
    """Exact current source fit/cal/guard constraint and operator bytes.
    Global incidence proof evaluated at trusted issuance, not silently
    accepted from arbitrary serialized/resealed record."""
    from hashlib import sha256
    from ..purple_hkb_packed_domains_jan01.domains import slots
    h=sha256(b'purple-projective-plane-v1'+lib.prior_digest(cand.fam)+bytes((cand.axis,*cand.anchors)))
    h.update(np.asarray([cand.fit_eps,bound],dtype='<f8').tobytes());h.update(cand.blob)
    td,_=tape.arrays(8);gd,_=guard_tape.arrays(8)
    for x,y in (td['fit'],td['validate'],gd['validate']):
        m=slots(x)==0;x=x[m];y=y[m]
        for a in (x.astype('<u1').tobytes(),y.astype('<f8').tobytes(),base_design(lib,cand.fam,x).astype('<f8').tobytes()):
            h.update(len(a).to_bytes(8,'little'));h.update(a)
    out=predict(lib,cand,all_cells(0)).astype('<f8').tobytes();h.update(out)
    return h.digest()

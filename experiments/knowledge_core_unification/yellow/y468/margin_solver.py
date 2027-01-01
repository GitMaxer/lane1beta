"""Detached global full-vocabulary multi-row protected margin solver.

Only actual eventful FIT decoder_input rows, fixed old score span, exact
registered vocabulary order. No native mutation, held rows, or EOS forcing.
Constraint generation over all vocabulary columns; numeric convex KKT proof.
"""
from dataclasses import dataclass
from hashlib import sha256
from numbers import Integral,Real
import math
import numpy as np
from scipy.optimize import linprog,minimize,nnls


def _mat(a):
    a=np.asarray(a)
    if a.ndim!=2 or a.dtype not in (np.float32,np.float64) or not np.isfinite(a).all():raise ValueError('finite FP32/64 actual-coordinate matrix')
    return a


def _sha(a):return sha256(repr((a.dtype.str,a.shape)).encode()+a.tobytes(order='C')).hexdigest()

def _real(v,lo,hi):
    if isinstance(v,(bool,np.bool_)) or not isinstance(v,Real) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('finite bounded scalar')
    return float(v)

def _int(v,lo,hi):
    if isinstance(v,(bool,np.bool_)) or not isinstance(v,Integral) or not lo<=v<=hi:raise ValueError('bounded integer')
    return int(v)

def _scores(X,W):
    out=np.empty((len(X),W.shape[1]),dtype='f8')
    for i in range(0,W.shape[1],4096):out[:,i:i+4096]=X@W[:,i:i+4096].astype('f8')
    return out

def _margins(scores,target):
    other=scores.copy();other[np.arange(len(scores)),target]=-np.inf
    return scores[np.arange(len(scores)),target]-other.max(1),other.argmax(1)


@dataclass(frozen=True)
class QPResult:
    status:str
    vector:np.ndarray|None
    dual:np.ndarray|None
    lower_norm:float|None
    norm:float|None
    primal_violation:float|None
    stationarity:float|None
    complementarity:float|None
    gap:float|None
    certificate:tuple|None


def _qp(H,h,h0,tol):
    """min .5||b||², H b≥h; h0=requested margin without guard.

    Any nonnegative dual lambda yields lower bound for requested (unguarded)
    relaxed problem; verified KKT also proves optimality of the guarded QP.
    LP infeasibility is called global only with a checked Farkas separator.
    """
    n=H.shape[1]
    if not len(h) or np.max(h,initial=0.)<=0:
        return QPResult('optimal',np.zeros(n),np.zeros(len(h)),0.,0.,0.,0.,0.,0.,None)
    lp=linprog(np.zeros(n),A_ub=-H,b_ub=-h,bounds=[(None,None)]*n,method='highs')
    if not lp.success:
        cert=linprog(-h0,A_eq=np.vstack((H.T,np.ones(len(h)))),b_eq=np.r_[np.zeros(n),1.],bounds=(0,None),method='highs')
        if cert.success:
            lam=cert.x;res=float(np.linalg.norm(H.T@lam));sep=float(h0@lam)
            if sep>10*tol and np.min(lam,initial=0.)>=0:return QPResult('farkas_candidate',None,None,None,None,None,None,None,None,(sep,res))
        return QPResult('refused_guard_or_numerics',None,None,None,None,None,None,None,None,None)
    def dual(lam):
        y=H.T@lam;return .5*float(y@y)-float(h@lam),H@y-h
    opt=minimize(dual,np.zeros(len(h)),jac=True,method='L-BFGS-B',bounds=[(0,None)]*len(h),options={'maxiter':6000,'ftol':1.e-15,'gtol':tol*.1})
    lam=np.maximum(opt.x,0.);b=H.T@lam
    def checks(b,lam):
        y=H.T@lam;slack=H@b-h
        primal=float(np.max(np.maximum(-slack,0.),initial=0.));stat=float(np.max(abs(b-y),initial=0.));comp=float(np.max(abs(lam*slack),initial=0.));gap=float(.5*(b@b) - (h@lam-.5*(y@y)))
        return primal,stat,comp,abs(gap)
    p,st,c,g=checks(b,lam)
    scale=max(1.,.5*float(b@b))
    if max(p,st,c,g/scale)>tol:
        primal=minimize(lambda x:(.5*float(x@x),x),lp.x,jac=True,method='SLSQP',constraints={'type':'ineq','fun':lambda x:H@x-h,'jac':lambda x:H},options={'maxiter':2000,'ftol':tol*.01})
        b=primal.x;active=np.flatnonzero(H@b-h<=10*tol);lam=np.zeros(len(h))
        if len(active):
            try:lam[active]=nnls(H[active].T,b,maxiter=max(1000,3*len(active)))[0]
            except RuntimeError:return QPResult('refused_kkt',None,None,None,None,None,None,None,None,None)
        p,st,c,g=checks(b,lam);scale=max(1.,.5*float(b@b))
    y=H.T@lam;lower=math.sqrt(max(0.,2*float(h0@lam-.5*(y@y))))
    if max(p,st,c,g/scale)>tol:return QPResult('refused_kkt',None,lam,lower,float(np.linalg.norm(b)),p,st,c,g,None)
    return QPResult('optimal',b,lam,lower,float(np.linalg.norm(b)),p,st,c,g,None)


def _system(F,base,y,cols,edges,margin,guard):
    idx={v:i for i,v in enumerate(cols)};r=F.shape[1];H=[];h=[]
    for i,j in edges:
        yy=int(y[i]);c=np.zeros((len(cols),r));c[idx[yy]]=F[i]
        if j in idx:c[idx[j]]-=F[i]
        H.append(c.ravel());h.append(margin-(base[i,yy]-base[i,j]))
    H=np.asarray(H,dtype='f8').reshape(len(edges),len(cols)*r);h=np.asarray(h,dtype='f8')
    return H,h+guard,h


@dataclass(frozen=True)
class SolveResult:
    status:str
    reason:str
    scope:str
    protected_rank:int
    projected_rank:int
    projected_singular:tuple[float,...]
    null_norms:tuple[float,...]
    baseline_margins:tuple[float,...]
    target_only_status:str
    target_only_norm:float|None
    columns:tuple[int,...]
    candidate_columns:np.ndarray|None
    delta_columns:np.ndarray|None
    norm:float|None
    lower_norm:float|None
    represented_norm:float|None
    old_drift:float|None
    fit_margins:tuple[float,...]|None
    rounds:int
    constraints:int
    primal_violation:float|None
    stationarity:float|None
    complementarity:float|None
    gap:float|None
    certificate:tuple|None
    workset_history:tuple
    base_sha:str


def solve(W,old_rows,fit_rows,targets,*,eos_id=50256,eventful,earned_eos,margin=.02,guard=2e-6,cap,scope='fit_only',rtol=1.e-12,tol=1.e-7,old_tol=2.e-6,max_rounds=64,max_columns=128,max_constraints=4096,add_per_row=4):
    """Exact real problem, numerically certified global minimum via workset.

    Targets are ordered vocabulary *column positions* (native range 50257).
    Full inactive columns fixed zero only in a relaxed subset problem. Once
    relaxed optimum obeys all V inequalities it is full-problem optimum by
    KKT/relaxation; omitted constraints lambda=0, omitted columns gradient=0.
    Candidate returned is sparse immutable columns of represented dtype; no
    mutation. FIT-only experiment, no independent CAL/native claim.
    """
    if scope!='fit_only':raise ValueError('explicit FIT-only solver scope')
    W=_mat(W);A=_mat(old_rows).astype('f8');X=_mat(fit_rows).astype('f8');d,V=W.shape
    if A.shape[1]!=d or X.shape[1]!=d or not 0<=len(A)<=256 or not 1<=len(X)<=64 or V<2:raise ValueError('bounded actual protected/FIT rows (empty exact protection allowed explicitly)')
    yy=np.asarray(targets)
    if yy.shape!=(len(X),) or yy.dtype.kind not in 'iu' or np.any(yy<0) or np.any(yy>=V):raise ValueError('actual ordered target columns')
    y=yy.astype(np.int64);eos_id=_int(eos_id,0,V-1)
    ev=tuple(eventful);ee=tuple(earned_eos)
    if len(ev)!=len(X) or len(ee)!=len(X) or any(type(v) is not bool for v in ev+ee) or any((int(t)==eos_id)!=e for t,e in zip(y,ee)):raise ValueError('explicit earned natural-prefix EOS row contract')
    margin=_real(margin,1.e-12,100.);guard=_real(guard,0,1.);cap=_real(cap,0,1.e6);rtol=_real(rtol,1.e-16,1.e-4);tol=_real(tol,1.e-12,1.e-4);old_tol=_real(old_tol,1.e-12,1.e-2);max_rounds=_int(max_rounds,1,128);max_columns=_int(max_columns,1,512);max_constraints=_int(max_constraints,1,16384);add_per_row=_int(add_per_row,1,16)
    pin=_sha(W);_,sa,Q=np.linalg.svd(A,full_matrices=False);rank=int(np.sum(sa>sa[0]*rtol)) if sa.size else 0;Q=Q[:rank]
    Z=X-(X@Q.T)@Q;_,sz,Vh=np.linalg.svd(Z,full_matrices=False);cutoff=max(float(np.linalg.norm(X,2)),float(sa[0]) if sa.size else 0.,1.e-100)*rtol;r=int(np.sum(sz>cutoff));Vh=Vh[:r];F=X@Vh.T;zn=np.linalg.norm(Z,axis=1);base=_scores(X,W);baseline,worst=_margins(base,y);targets_unique=tuple(sorted(set(map(int,y))))
    tc_status='not_run';tc_norm=None;history=[]
    def out(status,reason,cols=(),cand=None,delta=None,norm=None,lower=None,represented=None,drift=None,fm=None,rounds=0,nconstraints=0,qp=None,cert=None):
        if _sha(W)!=pin:raise RuntimeError('base projector mutated')
        if cand is not None:cand.setflags(write=False)
        if delta is not None:delta.setflags(write=False)
        return SolveResult(status,reason,scope,rank,r,tuple(map(float,sz)),tuple(map(float,zn)),tuple(map(float,baseline)),tc_status,tc_norm,tuple(cols),cand,delta,norm,lower,represented,drift,None if fm is None else tuple(map(float,fm)),rounds,nconstraints,None if qp is None else qp.primal_violation,None if qp is None else qp.stationarity,None if qp is None else qp.complementarity,None if qp is None else qp.gap,cert,tuple(history),pin)
    if not all(ev):return out('refused','eventless_fit_row')
    # True row collision / norm-reachability certificates, independent of
    # target-only constraint compression or numerical optimizer.
    for i in range(len(X)):
        for j in range(i):
            if y[i]!=y[j] and np.array_equal(X[i],X[j]):return out('global_infeasible','exact_conflicting_read_rows',cert=(j,i,int(y[j]),int(y[i])))
    for i in range(len(X)):
        deficit=margin-baseline[i];reach=math.sqrt(2.)*float(zn[i])*cap
        if deficit>reach+10*tol:return out('global_budget_infeasible','one_row_pairwise_reachability',cert=(i,int(worst[i]),float(deficit),reach))
        for j in range(i):
            if y[i]==y[j]:continue
            gap=float((base[i,y[i]]-base[i,y[j]])-(base[j,y[i]]-base[j,y[j]]));reach=math.sqrt(2.)*float(np.linalg.norm(Z[i]-Z[j]))*cap
            if np.array_equal(X[i],X[j]):return out('global_infeasible','exact_conflicting_read_rows',cert=(j,i,int(y[j]),int(y[i])))
            if 2*margin-gap>reach+10*tol:return out('global_budget_infeasible','conflicting_pair_reachability',cert=(j,i,gap,reach))
    if np.min(baseline)>=margin:
        return out('fit_only_candidate','no_update_already_margin',norm=0.,lower=0.,represented=0.,drift=0.,fm=baseline,cand=np.empty((d,0),dtype=W.dtype),delta=np.empty((d,0),dtype='f8'))
    if not r:return out('refused','no_numerically_resolved_nullspace')
    # Target-only restricted comparison (all target columns free, other columns
    # frozen): compare every target competitor and exact worst non-target.
    tc_edges=[];mask=np.ones(V,dtype=bool);mask[list(targets_unique)]=False
    for i,t in enumerate(y):
        tc_edges.extend((i,j) for j in targets_unique if j!=t)
        if mask.any():tc_edges.append((i,int(np.argmax(np.where(mask,base[i],-np.inf)))))
    if len(targets_unique)*r*len(tc_edges)<=8_000_000:
        H,h,h0=_system(F,base,y,targets_unique,tc_edges,margin,guard);tc=_qp(H,h,h0,tol)
        tc_norm=tc.norm
        if tc.lower_norm is not None and tc.lower_norm>cap+10*tol:tc_status='restricted_budget_infeasible'
        elif tc.status=='optimal' and tc.norm<=cap+tol:tc_status='restricted_real_feasible'
        elif tc.status=='farkas_candidate' and tc.certificate[0]>tc.certificate[1]*cap+10*tol:tc_status='restricted_budget_infeasible'
        else:tc_status=tc.status
    else:tc_status='bounded_refusal'
    # Global relaxed constraint generation. Use current worst competitor for
    # each row, then actual highest violated full-vocab margins after solve.
    edges={(i,int(j)) for i,j in enumerate(worst)}
    for round_i in range(1,max_rounds+1):
        edges=tuple(sorted(edges));cols=tuple(sorted(set(targets_unique)|{j for i,j in edges}));K=len(cols)
        if K>max_columns or len(edges)>max_constraints or len(edges)*K*r>8_000_000:return out('bounded_refusal','workset_size_limit',rounds=round_i,nconstraints=len(edges))
        H,h,h0=_system(F,base,y,cols,edges,margin,guard);qp=_qp(H,h,h0,tol)
        history.append((round_i,K,len(edges),qp.status,qp.norm,qp.lower_norm))
        if qp.status=='farkas_candidate':
            sep,res=qp.certificate
            # With finite norm cap, an approximate dual null residual is safe:
            # lambda*h <= (H.T@lambda)@b <= residual_norm*cap.
            if sep>res*cap+10*tol:return out('global_budget_infeasible','relaxed_farkas_cap_certificate',cols,rounds=round_i,nconstraints=len(edges),qp=qp,cert=qp.certificate)
            return out('refused','numerical_farkas_unresolved',cols,rounds=round_i,nconstraints=len(edges),qp=qp,cert=qp.certificate)
        # Any dual gives valid bound for requested (unguarded) full problem.
        if qp.lower_norm is not None and qp.lower_norm>cap+10*tol:return out('global_budget_infeasible','relaxed_dual_lower_bound',cols,norm=qp.norm,lower=qp.lower_norm,rounds=round_i,nconstraints=len(edges),qp=qp)
        if qp.status!='optimal':return out('refused',qp.status,cols,norm=qp.norm,lower=qp.lower_norm,rounds=round_i,nconstraints=len(edges),qp=qp)
        B=qp.vector.reshape(K,r).T;score=base.copy();score[:,list(cols)]+=F@B;fm,_=_margins(score,y)
        if np.min(fm)>=margin+guard-tol:
            # Relaxed optimum globally feasible: full problem optimum for guard.
            delta=Vh.T@B;old=W[:,list(cols)].astype('f8');candidate=(old+delta).astype(W.dtype);represented=candidate.astype('f8')-old
            norm=float(np.linalg.norm(delta));rn=float(np.linalg.norm(represented));drift=float(np.max(abs(A@represented),initial=0.));actual=base.copy();actual[:,list(cols)]+=X@represented;am,_=_margins(actual,y)
            if rn>cap+tol or drift>old_tol or np.min(am)<margin-tol:return out('refused','represented_precision_or_guard_cap',cols,norm=norm,lower=qp.lower_norm,represented=rn,drift=drift,fm=am,rounds=round_i,nconstraints=len(edges),qp=qp)
            return out('fit_only_candidate','global_KKT_and_full_vocabulary_feasible',cols,candidate,represented,norm,qp.lower_norm,rn,drift,am,round_i,len(edges),qp)
        new=set(edges)
        for i in range(len(X)):
            # Stable lexicographic sorted descending score; top scores are
            # strongest violations. No held inputs or stochastic tie-break.
            s=score[i].copy();s[y[i]]=-np.inf;threshold=score[i,y[i]]-(margin+guard)
            bad=np.flatnonzero(s>threshold+tol)
            order=sorted(map(int,bad),key=lambda j:(-s[j],j))
            for j in order[:add_per_row]:new.add((i,j))
        if len(new)==len(edges):return out('refused','unresolved_existing_constraint_numerics',cols,norm=qp.norm,lower=qp.lower_norm,rounds=round_i,nconstraints=len(edges),qp=qp)
        edges=new
    return out('bounded_refusal','round_limit',rounds=max_rounds,nconstraints=len(edges))

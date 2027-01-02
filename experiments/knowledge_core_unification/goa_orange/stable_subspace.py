"""Stable arbitrary subspace under whole-FIT-group rowspace perturbations.

For base orthonormal target rows Q and each leave-group fold basis Q_j,
A_j=Q Q_j^T Q_j Q^T. A coefficient subspace V is stable only when
lambda_min(V^T A_j V) >= threshold for every fold. Axis diagonals are
not sufficient. Select largest certified rank among deterministic bounded
candidate families, with a global rank upper bound from Courant-Fischer.
Two-dimensional rank-one maximin is solved by exact angular envelope
candidates (up to floating arithmetic), not an arbitrary grid. General
search is NOT a claimed global nonconvex optimizer unless rank upper
bound is reached. No facts, HKB authority or native execution permission.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from hashlib import sha256
from itertools import combinations
from math import comb
import json
import numpy as np

_GUARD=1e-10

def _frozen(a):
    a=np.asarray(a,dtype="<f8")
    return np.frombuffer(a.tobytes(),dtype="<f8").reshape(a.shape)

def _basis(q,d):
    q=np.asarray(q,dtype=float)
    if q.ndim!=2 or q.shape[1]!=d or len(q)>d or not np.isfinite(q).all()or not np.allclose(q@q.T,np.eye(len(q)),rtol=0,atol=2e-10):
        raise ValueError("finite orthonormal target rows")
    return q

def common_support(base_q,fold_qs):
    q=np.asarray(base_q,float)
    if q.ndim!=2 or not 1<=len(q)<=16 or not len(q)<=q.shape[1]<=128:
        raise ValueError("bounded nonzero base rowspace")
    q=_basis(q,q.shape[1])
    if not isinstance(fold_qs,(tuple,list))or not 2<=len(fold_qs)<=128:
        raise ValueError("bounded whole-group fold rowspaces")
    mats=[]
    for f in fold_qs:
        f=_basis(f,q.shape[1]);c=q@f.T;mats.append(c@c.T)
    A=np.stack(mats)
    if np.min(np.linalg.eigvalsh(A))<-_GUARD or np.max(np.linalg.eigvalsh(A))>1+_GUARD:
        raise ValueError("invalid rowspace support")
    return q,A

def canonical_rows(projector,rank):
    """Deterministic physical target-axis projection Gram-Schmidt basis.

    Depends on the subspace projector, not eigenvector signs/order.
    Fixed ambient axis order; double orthogonalization; verify dimension.
    """
    P=np.asarray(projector,float);d=P.shape[0]
    if P.shape!=(d,d)or not 0<=rank<=d or not np.isfinite(P).all():raise ValueError("finite projector")
    if rank==0:return np.zeros((0,d))
    rows=[]
    for i in range(d):
        v=P[:,i].copy()
        for _ in range(2):
            for z in rows:v-=float(v@z)*z
        norm=float(np.linalg.norm(v))
        if norm<=1e-9:continue
        v/=norm
        # First projected axis makes its pivot positive in exact arithmetic.
        if v[i]<0:v=-v
        rows.append(v)
        if len(rows)==rank:break
    R=np.stack(rows)if rows else np.zeros((0,d))
    if len(R)!=rank or not np.allclose(R@R.T,np.eye(rank),rtol=0,atol=2e-10)or not np.allclose(R.T@R,P,rtol=0,atol=2e-9):
        raise ValueError("canonical projector rank/orthogonality")
    return R

def worst_support(A,V):
    if V.shape[1]==0:return 0.
    z=np.einsum("ri,gij,jk->grk",V.T,A,V,optimize=True)
    return float(np.clip(np.min(np.linalg.eigvalsh(z)),0.,1.))

def _canonical_coeff(q,V):
    # Reconstruct a basis from ambient projector and return coefficients.
    P=(q.T@V)@(q.T@V).T
    R=canonical_rows(P,V.shape[1])
    C=q@R.T
    if not np.allclose(C.T@C,np.eye(V.shape[1]),rtol=0,atol=2e-10):
        raise ValueError("canonical coefficients outside base")
    return C,R

def _top(q,M,k):
    """Top support eigenspace with deterministic tied-boundary selection."""
    values,U=np.linalg.eigh(M);order=np.argsort(-values,kind="stable");values=values[order];U=U[:,order]
    chosen=[];i=0
    while i<k:
        j=i+1
        while j<len(values)and abs(values[j]-values[i])<=_GUARD:j+=1
        cluster=U[:,i:j]
        # Include entire cluster when possible. At a cutoff, canonical
        # physical axes choose an unambiguous slice of the tied subspace.
        if j<=k:chosen.append(cluster)
        else:
            P=(q.T@cluster)@(q.T@cluster).T
            R=canonical_rows(P,j-i);chosen.append(q@R[:k-i].T)
        i=j
    return np.concatenate(chosen,axis=1)

def _angular_envelope(A):
    """All stationary/intersection breakpoints of min_j q_j(theta), d=2."""
    c=(A[:,0,0]+A[:,1,1])/2
    a=(A[:,0,0]-A[:,1,1])/2;b=A[:,0,1]
    theta=[0.,np.pi]
    for x,y in zip(a,b):
        phi=float(np.arctan2(y,x));theta.extend((phi,phi+np.pi))
    for i in range(len(A)):
        for j in range(i):
            x,y=a[i]-a[j],b[i]-b[j];r=float(np.hypot(x,y))
            if r<=1e-14:continue
            val=float(-(c[i]-c[j])/r)
            if abs(val)<=1+1e-12:
                phi=float(np.arctan2(y,x));delta=float(np.arccos(np.clip(val,-1.,1.)))
                theta.extend((phi-delta,phi+delta))
    theta=np.asarray(theta);vectors=np.column_stack((np.cos(theta/2),np.sin(theta/2)))
    score=np.min(c[:,None]+a[:,None]*np.cos(theta)+b[:,None]*np.sin(theta),axis=0)
    # Return deterministic best and all near maximizers (limited by exact
    # candidate enumeration; ties resolved in physical projector space).
    best=float(np.max(score));idx=np.flatnonzero(score>=best-1e-12)
    return vectors[idx],len(theta),best

@dataclass(frozen=True,eq=False)
class StableSubspace:
    coefficients:np.ndarray # base rank x stable rank
    target_basis:np.ndarray # stable rank x target width
    worst_principal_support:float
    threshold:float
    rank_upper_bound:int
    optimal_rank_certified:bool
    method:str
    candidates_evaluated:int
    angular_candidates:int
    execution_permitted:bool=field(default=False,init=False)

    def __post_init__(self):
        V,R=_frozen(self.coefficients),_frozen(self.target_basis)
        if V.ndim!=2 or R.ndim!=2 or V.shape[1]!=len(R) or not np.isfinite(V).all()or not np.isfinite(R).all()or not np.allclose(V.T@V,np.eye(len(R)),rtol=0,atol=2e-10)or not np.allclose(R@R.T,np.eye(len(R)),rtol=0,atol=2e-10):
            raise ValueError("finite orthonormal stable factors")
        object.__setattr__(self,"coefficients",V);object.__setattr__(self,"target_basis",R)

    @property
    def rank(self):return len(self.target_basis)
    @property
    def unknown_target_rank(self):return self.target_basis.shape[1]-self.rank
    @property
    def digest(self):
        h=sha256(json.dumps((self.coefficients.shape,self.target_basis.shape,self.worst_principal_support,
                            self.threshold,self.rank_upper_bound,self.optimal_rank_certified,self.method,
                            self.candidates_evaluated,self.angular_candidates),separators=(",",":")).encode())
        h.update(self.coefficients.tobytes());h.update(self.target_basis.tobytes())
        return h.hexdigest()

def select_stable_subspace(base_q,fold_qs,*,threshold=.80,max_worst_folds=8,iterations=8,axis_budget=256):
    q,A=common_support(base_q,fold_qs);r,d=q.shape
    if not 0<threshold<1 or type(max_worst_folds)is not int or not 1<=max_worst_folds<=16 or type(iterations)is not int or not 0<=iterations<=16 or type(axis_budget)is not int or not 1<=axis_budget<=512:
        raise ValueError("bounded stable search policy")
    # Conservative upper bound: no k-dimensional restricted eigenspace
    # can have min support >= tau if an individual A has <k eigenvalues
    # above tau. Relax numerical boundary for upper (not lower) bound.
    upper=int(np.min(np.sum(np.linalg.eigvalsh(A)>=threshold-_GUARD,axis=1)))
    mean=A.mean(axis=0);ident=np.eye(r);diag=np.min(np.diagonal(A,axis1=1,axis2=2),axis=0)
    tested=0;angular=0;angular_best=None
    for k in range(upper,0,-1):
        pool=[]
        def consider(V,method):
            nonlocal tested
            tested+=1
            if V.shape!=(r,k):raise ValueError("candidate rank")
            support=worst_support(A,V)
            if support<threshold+_GUARD:return
            C,R=_canonical_coeff(q,V);support=worst_support(A,C)
            if support<threshold+_GUARD:return
            # Deterministic canonical ambient projector tie key. Quantize
            # only tie-breaking key, never exposed basis or qualification.
            key=tuple(np.round((R.T@R).ravel(),12))
            pool.append((support,key,method,C,R))
        if k==r:
            consider(ident,"whole_span")
        elif r==2 and k==1:
            vectors,angular,angular_best=_angular_envelope(A)
            if angular_best>=threshold+_GUARD:
                # Deduplicate equivalent signed vectors by physical
                # projector for deterministic, bounded tie evaluation.
                seen=set()
                for v in vectors:
                    z=q.T@v;key=tuple(np.round(np.outer(z,z).ravel(),12))
                    if key not in seen:seen.add(key);consider(v[:,None],"angular_envelope")
        else:
            consider(ident[:,:k],"fixed_prefix")
            # Strong axis control on all subsets when bounded; otherwise
            # deterministic best-axis support order. Same rank, no CAL.
            if comb(r,k)<=axis_budget:
                for subset in combinations(range(r),k):consider(ident[:,subset],"axis_subset")
            else:
                ids=np.argsort(-diag,kind="stable")[:k];consider(ident[:,ids],"axis_support")
            V=_top(q,mean,k);consider(V,"mean_projector")
            # Worst folds determined exclusively from current candidate's
            # numerical rowspace, not outcomes/CAL/HELD.
            vals=np.linalg.eigvalsh(np.einsum("ri,gij,jk->grk",V.T,A,V,optimize=True))[:,0]
            for j in np.argsort(vals,kind="stable")[:max_worst_folds]:
                consider(_top(q,A[j],k),"individual_fold")
                consider(_top(q,(mean+A[j])*.5,k),"mean_worst_blend")
            counts=np.ones(len(A))
            for _ in range(iterations):
                V=_top(q,np.einsum("g,gij->ij",counts,A)/counts.sum(),k)
                consider(V,"iterated_worst")
                vals=np.linalg.eigvalsh(np.einsum("ri,gij,jk->grk",V.T,A,V,optimize=True))[:,0]
                counts[int(np.argmin(vals))]+=1
        if pool:
            best=max(p[0]for p in pool)
            winner=min((p for p in pool if p[0]>=best-1e-12),key=lambda p:(p[1],p[2]))
            score,_,method,C,R=winner
            return StableSubspace(C,R,score,float(threshold),upper,k==upper,method,tested,angular)
    # Bound-zero or exact 2D envelope can certify no feasible rank; the
    # guard makes borderline cases conservative (not an exact existential
    # assertion if at the floating threshold).
    if r==2 and angular_best is not None and angular_best<threshold-_GUARD:upper=0
    return StableSubspace(np.zeros((r,0)),np.zeros((0,d)),0.,float(threshold),upper,upper==0,
                          "no_certified_subspace",tested,angular)

def fixed_subspace(base_q,fold_qs,rank,*,method,threshold=.80,axis_budget=256):
    """Equal-rank strong controls (not necessarily stability-qualified)."""
    q,A=common_support(base_q,fold_qs);r,d=q.shape
    if not 1<=rank<=r or method not in ("prefix","axis","mean") or not 0<threshold<1:
        raise ValueError("fixed control rank and method")
    I=np.eye(r);tested=1
    if method=="prefix":V=I[:,:rank]
    elif method=="mean":V=_top(q,A.mean(0),rank)
    else:
        if comb(r,rank)<=axis_budget:
            candidates=[I[:,s]for s in combinations(range(r),rank)]
            vals=[worst_support(A,v)for v in candidates];V=candidates[int(np.argmax(vals))];tested=len(candidates)
        else:
            diag=np.min(np.diagonal(A,axis1=1,axis2=2),axis=0)
            V=I[:,np.argsort(-diag,kind="stable")[:rank]]
    C,R=_canonical_coeff(q,V);support=worst_support(A,C)
    upper=int(np.min(np.sum(np.linalg.eigvalsh(A)>=threshold-_GUARD,axis=1)))
    return StableSubspace(C,R,support,float(threshold),upper,rank==upper and support>=threshold+_GUARD,
                          method,tested,0)

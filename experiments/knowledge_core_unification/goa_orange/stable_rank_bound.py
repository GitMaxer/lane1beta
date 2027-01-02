"""Convex-mixture upper certificate for stable subspace rank.

Any V satisfying V.T A_j V >= tau I for every fold also satisfies
V.T (sum w_j A_j) V >= tau I for nonnegative simplex weights w.
A single verified mixture and obstructed tail subspace prove a global
rank upper bound. No claim to solve nonconvex feasibility or predictive
truth. Search over deterministic rational simplex candidates; independent
verification uses current numeric rowspaces, weights, eigenvalues and
a conservative Rayleigh/Gershgorin tail obstruction, not search status.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from hashlib import sha256
from itertools import combinations
from math import gcd
from functools import reduce
import json
import numpy as np
from .stable_subspace import common_support,_GUARD

def _frozen(x):
    a=np.asarray(x,dtype="<f8")
    return np.frombuffer(a.tobytes(),dtype="<f8").reshape(a.shape)

def _input_digest(q,A):
    h=sha256(json.dumps((q.shape,A.shape),separators=(",",":")).encode())
    h.update(np.asarray(q,dtype="<f8").tobytes());h.update(np.asarray(A,dtype="<f8").tobytes())
    return h.hexdigest()

def _margin(A):
    return max(_GUARD,1024*np.finfo(float).eps*A.shape[0]*A.shape[1])

def _counts(c):
    c=tuple(int(x)for x in c);v=reduce(gcd,c)
    return tuple(x//v for x in c)if v>1 else c

def _valid_counts(c,n):
    return type(c)is tuple and len(c)==n and all(type(x)is int and 0<=x<=1<<30 for x in c)and 0<sum(c)<=1<<31 and _counts(c)==c

def _mix(A,counts):
    return np.einsum("g,gij->ij",np.asarray(counts,dtype=float)/sum(counts),A,optimize=True)

def _tail_bound(M,W):
    """Conservative upper Rayleigh bound on span(W), not just eigen label.

    Gershgorin upper bound for W.T M W divided by lower Gram bound
    ensures support below tau for every coefficient vector in this tail.
    """
    if W.shape[1]==0:return None
    gram=W.T@W;B=W.T@M@W
    gl=float(np.min(np.diag(gram)-(np.sum(abs(gram),axis=1)-abs(np.diag(gram)))))
    upper=float(np.max(np.diag(B)+(np.sum(abs(B),axis=1)-abs(np.diag(B)))))
    if gl<=0 or not np.isfinite(upper):return None
    return max(0.,upper)/gl

@dataclass(frozen=True,eq=False)
class RankUpperCertificate:
    input_digest:str
    threshold:float
    upper_bound:int
    weights_counts:tuple[int,...]
    mixture_eigenvalues:tuple[float,...]
    obstructed_coefficients:np.ndarray
    tail_rayleigh_upper:float|None
    numerical_margin:float
    execution_permitted:bool=field(default=False,init=False)

    def __post_init__(self):
        object.__setattr__(self,"obstructed_coefficients",_frozen(self.obstructed_coefficients))

    @property
    def digest(self):
        W=self.obstructed_coefficients
        h=sha256(json.dumps((self.input_digest,self.threshold,self.upper_bound,self.weights_counts,
                self.mixture_eigenvalues,W.shape,self.tail_rayleigh_upper,self.numerical_margin),
                separators=(",",":")).encode())
        h.update(W.tobytes());return h.hexdigest()

def _make_certificate(q,A,counts,threshold):
    r=len(q);M=_mix(A,counts);margin=_margin(A)
    eigen=np.linalg.eigvalsh(M);ev,U=np.linalg.eigh(M)
    # First try largest obstructed tail suggested by eigenvalues; if the
    # independently computed conservative tail bound is too close to
    # threshold, reduce obstruction dimension rather than overclaim.
    tail=int(np.sum(eigen<threshold-margin))
    while tail:
        W=U[:,:tail].copy()
        for i in range(tail):
            ambient=q.T@W[:,i];j=int(np.argmax(abs(ambient)))
            if ambient[j]<0:W[:,i]*=-1
        bound=_tail_bound(M,W)
        if bound is not None and bound<threshold-margin:break
        tail-=1
    if tail==0:W=np.zeros((r,0));bound=None
    return RankUpperCertificate(_input_digest(q,A),float(threshold),r-tail,counts,
                                tuple(map(float,eigen)),W,bound,margin)

def verify_upper_certificate(base_q,fold_qs,certificate,*,expected_threshold=None):
    """Independent deterministic verification; never trusts search outcome."""
    try:
        q,A=common_support(base_q,fold_qs);r=len(q)
        if (type(certificate)is not RankUpperCertificate or certificate.input_digest!=_input_digest(q,A)
            or not 0<certificate.threshold<1 or (expected_threshold is not None and certificate.threshold!=expected_threshold)
            or type(certificate.upper_bound)is not int
            or not 0<=certificate.upper_bound<=r or not _valid_counts(certificate.weights_counts,len(A))
            or certificate.numerical_margin!=_margin(A)):
            return False
        W=certificate.obstructed_coefficients
        if W.shape!=(r,r-certificate.upper_bound)or not np.isfinite(W).all()or not np.allclose(W.T@W,np.eye(W.shape[1]),rtol=0,atol=2e-10):return False
        M=_mix(A,certificate.weights_counts)
        if tuple(map(float,np.linalg.eigvalsh(M)))!=certificate.mixture_eigenvalues:return False
        if W.shape[1]==0:return certificate.tail_rayleigh_upper is None
        bound=_tail_bound(M,W)
        return bool(bound is not None and bound==certificate.tail_rayleigh_upper and
                    bound<certificate.threshold-certificate.numerical_margin)
    except (ValueError,np.linalg.LinAlgError,ArithmeticError,TypeError):
        return False

@dataclass(frozen=True)
class RankBoundSearch:
    certificate:RankUpperCertificate
    individual_upper:int
    mean_upper:int
    pair_upper:int
    final_upper:int
    known_feasible_rank:int
    candidates_evaluated:int
    pair_candidates:int
    descent_candidates:int
    winning_method:str
    unresolved_rank_gap:int
    execution_permitted:bool=field(default=False,init=False)

def _blend_grid(counts,j,step,den=65536):
    w=np.asarray(counts,dtype=float)/sum(counts);w*=1-step;w[j]+=step
    raw=w*den;base=np.floor(raw).astype(np.int64)
    remain=den-int(base.sum())
    if remain>0:base[np.argsort(-(raw-base),kind="stable")[:remain]]+=1
    elif remain<0:
        order=np.argsort(raw-base,kind="stable")
        for i in order:
            if remain==0:break
            if base[i]>0:base[i]-=1;remain+=1
    if int(base.sum())!=den:raise ValueError("simplex quantization")
    return _counts(base)

def search_rank_upper(base_q,fold_qs,*,threshold=.80,known_feasible_rank=0,max_pairs=256,iterations=12,early_stop=True):
    q,A=common_support(base_q,fold_qs);r=len(q);n=len(A);margin=_margin(A)
    if not 0<threshold<1 or type(known_feasible_rank)is not int or not 0<=known_feasible_rank<=r or type(max_pairs)is not int or not 0<=max_pairs<=1024 or type(iterations)is not int or not 0<=iterations<=32 or type(early_stop)is not bool:
        raise ValueError("bounded rank upper search policy")
    # Search objective minimizes the (known lower rank + 1)-th largest
    # eigenvalue. Any actual tail proof—not convergence—certifies bound.
    target=min(r,known_feasible_rank+1)
    records={};methods={};pair_count=descent_count=0
    def consider(c,method):
        nonlocal pair_count,descent_count
        c=_counts(c)
        if c in records:return records[c]
        if not _valid_counts(c,n):raise ValueError("rational simplex")
        ev=np.linalg.eigvalsh(_mix(A,c));upper=int(np.sum(ev>=threshold-margin))
        objective=float(ev[-target]);records[c]=(upper,objective)
        methods[c]=method
        if method=="pair":pair_count+=1
        if method=="descent":descent_count+=1
        return records[c]
    def order(c):
        return (*records[c],sum(x>0 for x in c),sum(c),c)
    vertices=[]
    for i in range(n):
        c=tuple(int(i==j)for j in range(n));vertices.append(c);consider(c,"single_fold")
    # Independently verify candidate bound before using it. Numeric eigen
    # count alone is not the final obstruction certificate.
    individual_cert=_make_certificate(q,A,min(vertices,key=order),threshold)
    individual=individual_cert.upper_bound
    mean_c=(1,)*n;consider(mean_c,"uniform_mean")
    mean_cert=_make_certificate(q,A,mean_c,threshold)
    mean_upper=min(individual,mean_cert.upper_bound)
    if known_feasible_rank>individual:raise ValueError("known feasible rank contradicts individual bound")
    def winner():
        # Verify best candidates in deterministic order until actual tail
        # certificate matches best numerical upper. If near threshold,
        # retain strongest verified proof (may be weaker than estimate).
        best=individual_cert;best_method="single_fold"
        for c in sorted(records,key=order):
            if records[c][0]>best.upper_bound:break
            cert=_make_certificate(q,A,c,threshold)
            if cert.upper_bound<best.upper_bound or (
                cert.upper_bound==best.upper_bound and order(c)<order(best.weights_counts)):
                best,best_method=cert,methods[c]
            if best.upper_bound==records[c][0] and c==best.weights_counts:break
        if not verify_upper_certificate(q,fold_qs,best,expected_threshold=threshold):raise ValueError("independent upper verification failed")
        if best.upper_bound<known_feasible_rank:raise ValueError("upper proof contradicts known feasible rank")
        return best,best_method
    def closed(c):
        if not early_stop or records[c][0]>known_feasible_rank:return None
        cert=_make_certificate(q,A,c,threshold)
        if cert.upper_bound<known_feasible_rank:raise ValueError("upper proof contradicts known feasible rank")
        if cert.upper_bound==known_feasible_rank and verify_upper_certificate(q,fold_qs,cert,expected_threshold=threshold):return cert
        return None
    best,method=winner();pair_upper=best.upper_bound
    if best.upper_bound>known_feasible_rank and max_pairs:
        # All pairs for n<=23 under default budget; larger fold sets choose
        # most promising deterministic pair midpoint spectra. Count
        # pre-screening work separately? Evaluate at most max_pairs pairs
        # sorted by individual objective (no held scores).
        ids=sorted(range(n),key=lambda j:order(vertices[j]))
        stop=None
        for i,j in list(combinations(ids,2))[:max_pairs]:
            for wi,wj in ((1,1),(1,3),(3,1)):
                c=[0]*n;c[i]=wi;c[j]=wj;c=_counts(c);consider(c,"pair")
                stop=closed(c)
                if stop is not None:break
            if stop is not None:break
        if stop is not None:best,method=stop,"pair"
        else:best,method=winner()
        pair_upper=best.upper_bound
    if best.upper_bound>known_feasible_rank and iterations:
        # Start from up to three deterministic promising candidates.
        # k-th eigen derivative points towards a lower-value fold; try
        # rational simplex steps. Nonconvex objective, no convergence
        # guarantee; every evaluated proof remains independently valid.
        seeds=sorted(records,key=order)[:3];stop=None
        for seed in seeds:
            c=seed
            for _ in range(iterations):
                M=_mix(A,c);ev,U=np.linalg.eigh(M);v=U[:,-target]
                derivative=np.einsum("i,gij,j->g",v,A,v,optimize=True)
                proposals=[]
                for j in np.argsort(derivative,kind="stable")[:min(3,n)]:
                    for step in (.5,.25,.125,.0625):
                        z=_blend_grid(c,int(j),step);consider(z,"descent");proposals.append(z)
                        stop=closed(z)
                        if stop is not None:break
                    if stop is not None:break
                if stop is not None:break
                new=min((c,*proposals),key=order)
                if records[new]>=records[c]and new==c:break
                if records[new][0]<=known_feasible_rank:break
                if new==c:break
                c=new
            if stop is not None:break
        if stop is not None:best,method=stop,"descent"
        else:best,method=winner()
    return RankBoundSearch(best,individual,mean_upper,pair_upper,best.upper_bound,known_feasible_rank,
                           len(records),pair_count,descent_count,method,best.upper_bound-known_feasible_rank)

"""Explicit observed coordinate rows close (or fail to close) transport span.

Known candidate intermediate rowspace R is NOT factual. Additional rows
B must be actually observed by caller. Select exact downstream coefficient
directions in span([R;B]); no unknown complement filling or unobserved
measurement service. Hypothetical arbitrary operator measurements are
reported only as an algebraic scalar lower bound, never a read API.
Bounded exhaustive coordinate-block selection, independent of values.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from itertools import combinations
import numpy as np
from .stable_subspace import canonical_rows

def _frozen(a):
    a=np.asarray(a,dtype="<f8")
    return np.frombuffer(a.tobytes(),dtype="<f8").reshape(a.shape)

def _inputs(R,W,blocks):
    R,W=np.asarray(R,float),np.asarray(W,float)
    if (R.ndim!=2 or W.ndim!=2 or R.shape[1]!=W.shape[0]or not 1<=W.shape[0]<=128
        or not 1<=W.shape[1]<=128 or len(R)>W.shape[0]or not np.isfinite(R).all()
        or not np.isfinite(W).all()or not np.allclose(R@R.T,np.eye(len(R)),rtol=0,atol=2e-10)
        or type(blocks)is not tuple or len(blocks)>12):
        raise ValueError("bounded finite exact rowspace/block policy")
    seen=set()
    for block in blocks:
        if (type(block)is not tuple or not block or tuple(sorted(set(block)))!=block
            or any(type(i)is not int or not 0<=i<W.shape[0]for i in block)or set(block)&seen):
            raise ValueError("disjoint explicit coordinate blocks")
        seen.update(block)
    return R,W

def _row_basis(R,coords):
    d=R.shape[1]
    stacked=np.concatenate((R,np.eye(d)[list(coords)]),axis=0)
    if not len(stacked):return np.zeros((0,d))
    _,s,Vt=np.linalg.svd(stacked,full_matrices=False)
    tol=128*np.finfo(float).eps*max(stacked.shape)*max(1.,float(s[0]))
    # Only machine-rank determination; treat borderline dimensions
    # conservatively as not independently observed.
    active=s>tol
    return Vt[active]

def _exact_coeff(R,W,coords):
    d,k=W.shape;S=_row_basis(R,coords)
    L=(np.eye(d)-S.T@S)@W
    _,s,Vt=np.linalg.svd(L,full_matrices=True)
    tol=128*np.finfo(float).eps*max(L.shape)*max(1.,float(np.linalg.norm(W,ord=2)))
    ids=[i for i in range(k)if i>=len(s)or s[i]<=tol/16]
    N=Vt[ids].T if ids else np.zeros((k,0))
    if len(ids):
        # Canonical coefficient row-space, no arbitrary SVD signs.
        N=canonical_rows(N@N.T,len(ids)).T
        residual=float(np.linalg.norm(L@N,ord=2))
        if residual>tol:N=np.zeros((k,0));residual=0.
    else:residual=0.
    return N,tuple(map(float,s)),float(tol),residual,len(S)

@dataclass(frozen=True,eq=False)
class WitnessSpanPlan:
    block_indices:tuple[int,...]
    coordinate_indices:tuple[int,...]
    exact_coefficients:np.ndarray
    numeric_known_source_rank:int
    downstream_width:int
    leakage_singular_values:tuple[float,...]
    null_tolerance:float
    null_residual:float
    budget:int
    candidates_evaluated:int
    objective:str
    inferred_sensitivity:float|None=None
    observed_sensitivity:float|None=None
    execution_permitted:bool=field(default=False,init=False)

    def __post_init__(self):
        object.__setattr__(self,"exact_coefficients",_frozen(self.exact_coefficients))

    @property
    def exact_rank(self):return self.exact_coefficients.shape[1]
    @property
    def unknown_downstream_rank(self):return self.downstream_width-self.exact_rank

def select_witness_span(R,W,blocks,*,budget,target_rank=None):
    """Exhaustive bounded subset of supplied blocks, no value access.

    Budget is observed scalar coordinates, not HKB calls. The objective
    is reach target rank with minimal scalar/block cost; if unreachable,
    maximize exact rank then minimize cost. No global optimum claimed
    beyond declared block collection (<=12).
    """
    R,W=_inputs(R,W,blocks);k=W.shape[1]
    if type(budget)is not int or not 0<=budget<=W.shape[0]or (target_rank is not None and
        (type(target_rank)is not int or not 0<=target_rank<=k)):
        raise ValueError("bounded declared coordinate budget")
    target=k if target_rank is None else target_rank
    choices=[]
    for n in range(len(blocks)+1):
        for ids in combinations(range(len(blocks)),n):
            cost=sum(len(blocks[i])for i in ids)
            if cost<=budget:choices.append((cost,n,ids))
    # Scan from lowest cost. Once target reached, no more expensive plan
    # is needed; if not reachable, all allowable subsets are evaluated.
    choices.sort();best=None;tests=0
    for cost,n,ids in choices:
        coords=tuple(sorted(j for i in ids for j in blocks[i]));N,s,tol,residual,known=_exact_coeff(R,W,coords);tests+=1
        score=(-N.shape[1],cost,n,ids)
        if best is None or score<best[0]:best=(score,ids,coords,N,s,tol,residual,known)
        if N.shape[1]>=target:
            best=(score,ids,coords,N,s,tol,residual,known);break
    _,ids,coords,N,s,tol,residual,known=best
    inf,obs=_sensitivity(R,W,coords,N)
    return WitnessSpanPlan(ids,coords,N,known,k,s,tol,residual,budget,tests,
              "target_rank_minimum_cost"if N.shape[1]>=target else "maximum_exact_rank_under_budget",inf,obs)

def _sensitivity(R,W,coords,N):
    """Geometry-only amplification of inferred overlap/observed residual.

    For inferred coordinate error du, the conditional exact downstream
    perturbation is du (R - R B.T pinv(M.T)) W N. No error/noise radius
    is assumed; this is a linear sensitivity norm, not a guarantee of
    prediction truth.
    """
    if not N.shape[1]:return None,None
    d=R.shape[1]
    B=np.eye(d)[list(coords)];M=B@(np.eye(d)-R.T@R)
    J=np.linalg.pinv(M.T,rcond=128*np.finfo(float).eps*max(M.shape)) if len(coords)else np.zeros((0,d))
    K=(R-R[:,list(coords)]@J)@W@N
    E=J@W@N
    return (float(np.linalg.norm(K,ord=2))if K.size else 0.,float(np.linalg.norm(E,ord=2))if E.size else 0.)

def witness_span_frontier_comparison(R,W,blocks,budgets):
    """Shared exact subset evaluation, lexicographic and conditioned ties.

    Both first maximize exact rank then minimize scalar cost/block count.
    Conditioned path changes only same-rank/same-cost ties, based on
    exact FIT geometry sensitivity, never the observed values.
    """
    R,W=_inputs(R,W,blocks);k=W.shape[1]
    if type(budgets)is not tuple or not budgets or any(type(b)is not int or not 0<=b<=W.shape[0]for b in budgets):
        raise ValueError("declared frontier budgets")
    choices=[]
    for n in range(len(blocks)+1):
        for ids in combinations(range(len(blocks)),n):
            cost=sum(len(blocks[i])for i in ids)
            if cost<=max(budgets):choices.append((cost,n,ids))
    choices.sort();best={};conditioned={};tests=0;reached=None
    for cost,n,ids in choices:
        if reached is not None and cost>reached:break
        coords=tuple(sorted(j for i in ids for j in blocks[i]));N,s,tol,residual,known=_exact_coeff(R,W,coords);tests+=1
        primary=(-N.shape[1],cost,n)
        possible=[b for b in budgets if cost<=b and (b not in best or primary<=best[b][0][:3])]
        if possible:
            inf,obs=_sensitivity(R,W,coords,N)
            rawscore=(*primary,ids);condscore=(*primary,0. if inf is None else inf,0. if obs is None else obs,ids)
            record=(ids,coords,N,s,tol,residual,known,inf,obs)
            for budget in possible:
                if budget not in best or rawscore<best[budget][0]:best[budget]=(rawscore,record)
                if budget not in conditioned or condscore<conditioned[budget][0]:conditioned[budget]=(condscore,record)
        if N.shape[1]==k and reached is None:reached=cost
    out=[]
    for records,mode in ((best,"lexicographic"),(conditioned,"conditioned")):
        rr=[]
        for b in budgets:
            _,record=records[b];ids,coords,N,s,tol,residual,known,inf,obs=record
            rr.append(WitnessSpanPlan(ids,coords,N,known,k,s,tol,residual,b,tests,
                        ("target_rank_minimum_cost"if N.shape[1]==k else "maximum_exact_rank_under_budget")+":"+mode,inf,obs))
        out.append(tuple(rr))
    return tuple(out)

def witness_span_frontier(R,W,blocks,budgets):
    return witness_span_frontier_comparison(R,W,blocks,budgets)[0]

def prefix_witness_span(R,W,blocks,*,budget):
    R,W=_inputs(R,W,blocks)
    if type(budget)is not int or not 0<=budget<=W.shape[0]:raise ValueError("coordinate budget")
    ids=[];cost=0
    for i,b in enumerate(blocks):
        if cost+len(b)>budget:break
        ids.append(i);cost+=len(b)
    coords=tuple(sorted(j for i in ids for j in blocks[i]));N,s,tol,residual,known=_exact_coeff(R,W,coords)
    inf,obs=_sensitivity(R,W,coords,N)
    return WitnessSpanPlan(tuple(ids),coords,N,known,W.shape[1],s,tol,residual,budget,1,"fixed_prefix",inf,obs)

def hypothetical_scalar_lower_bound(R,W):
    """Rank of unknown leakage; hypothetical arbitrary linear sensors only."""
    R,W=_inputs(R,W,())
    L=(np.eye(W.shape[0])-R.T@R)@W
    U,s,Vt=np.linalg.svd(L,full_matrices=False);tol=128*np.finfo(float).eps*max(L.shape)*max(1.,float(np.linalg.norm(W,ord=2)))
    rank=int(np.sum(s>tol/16))
    # These directions are NOT actually observed. Returned as diagnostic
    # rows for held audit only, not a witness or HKB API.
    return rank,U[:,:rank].T

@dataclass(frozen=True)
class ObservedSpanProjection:
    status:str
    exact_coordinates:tuple[float,...]=()
    consistency_residual:float|None=None
    unknown_downstream_rank:int=0
    execution_permitted:bool=field(default=False,init=False)

def observation_consistency(R,origin,known_coordinates,observed_indices,observed_values):
    """Check all caller-observed rows against inferred known overlap."""
    R=np.asarray(R,float);t=np.asarray(origin,float);u=np.asarray(known_coordinates,float)
    idx=tuple(observed_indices);v=np.asarray(observed_values,float)
    if (R.ndim!=2 or t.shape!=(R.shape[1],)or u.shape!=(len(R),)or v.shape!=(len(idx),)
        or tuple(sorted(set(idx)))!=idx or any(type(i)is not int or not 0<=i<R.shape[1]for i in idx)
        or not all(np.isfinite(a).all()for a in (R,t,u,v))or
        not np.allclose(R@R.T,np.eye(len(R)),rtol=0,atol=2e-10)):
        raise ValueError("finite actual observed row consistency input")
    base=u@R+t;B=np.eye(R.shape[1])[list(idx)];M=B@(np.eye(R.shape[1])-R.T@R)
    measured=v-base[list(idx)]
    if len(idx):
        delta=np.linalg.lstsq(M,measured,rcond=128*np.finfo(float).eps*max(M.shape))[0]
        consistency=float(np.linalg.norm(M@delta-measured))
    else:delta=np.zeros(R.shape[1]);consistency=0.
    guard=128*np.finfo(float).eps*max(1,R.shape[1],len(idx))*max(1.,float(np.linalg.norm(v)),float(np.linalg.norm(base)))
    ok=consistency<=guard and float(np.linalg.norm(delta@R.T))<=guard*max(1.,float(np.linalg.norm(delta)))
    return ok,base,delta,consistency

def project_observed_span(R,W,origin,known_coordinates,observed_indices,observed_values,plan,*,offset=None):
    """Conditional exact linear projection from inferred R + observed axes.

    Only actual supplied values in declared plan may be used. If redundant
    observations contradict inferred R, refuse rather than overwrite,
    average, or manufacture a complete intermediate point. Output is
    exact for the *conditional linear model*, never verified target truth.
    """
    R,W=_inputs(R,W,())
    t,u=np.asarray(origin,float),np.asarray(known_coordinates,float)
    idx=tuple(observed_indices);v=np.asarray(observed_values,float)
    o=np.zeros(W.shape[1])if offset is None else np.asarray(offset,float)
    if (type(plan)is not WitnessSpanPlan or idx!=plan.coordinate_indices or t.shape!=(R.shape[1],)
        or tuple(sorted(set(idx)))!=idx or u.shape!=(len(R),)or v.shape!=(len(idx),)or o.shape!=(W.shape[1],)
        or not all(np.isfinite(a).all()for a in (t,u,v,o))or plan.downstream_width!=W.shape[1]):
        raise ValueError("exact projection inputs and observed row identity")
    # Recompute actual span; forged coefficient or omitted observation
    # cannot authorize a different downstream direction.
    N,_,tol,_,_=_exact_coeff(R,W,idx)
    if N.shape!=plan.exact_coefficients.shape or not np.array_equal(N,plan.exact_coefficients):
        return ObservedSpanProjection("wrong_observed_span_plan",unknown_downstream_rank=W.shape[1])
    if not plan.exact_rank:return ObservedSpanProjection("no_exact_downstream_overlap",unknown_downstream_rank=W.shape[1])
    ok,base,delta,consistency=observation_consistency(R,t,u,idx,v)
    if not ok:
        return ObservedSpanProjection("observed_candidate_conflict",consistency_residual=consistency,
                                      unknown_downstream_rank=W.shape[1])
    z=(base@W+delta@W+o)@plan.exact_coefficients
    return ObservedSpanProjection("conditional_exact_candidate_only",tuple(map(float,z)),consistency,
                                  plan.unknown_downstream_rank)

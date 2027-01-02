"""Complement-space private rank upper pruning for exact witness planning.

For observed coordinate set O and unobserved Z, a downstream combination
c is spanned by [R; B_O] iff W_Z c is spanned by R_Z.T. Thus test
residual in unobserved coordinates instead of a full d x d projector.
Use this ONLY as conservative private upper bound on exact retained
rank. Ambiguous condition/boundary never prunes. Every candidate that
can improve/tie exact rank+cost is rescored with the original strict
full-space SVD and original exact conditioning/tie arithmetic. Final
plans identical on tested panels. No HKB/current-source shortcut.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from itertools import combinations
import numpy as np
from .observed_span import _inputs,_exact_coeff,_sensitivity,WitnessSpanPlan

@dataclass(frozen=True)
class ComplementProbe:
    upper_rank:int
    nonzero_certified:int
    guard_reason:str|None
    augmented_singular_values:tuple[float,...]
    error_guard:float
    logical_workspace_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def _workspace(d,r,k,m,z):
    # Conservative logical array estimate, not OS/BLAS RSS. Strict
    # projector path creates dxd arrays, complement probe doesn't.
    strict=8*(3*d*d+2*(r+m)*d+2*d*k+2*k*k+2*(r+m)*(r+m))
    probe=8*(2*z*r+z*k+2*z*(r+k)+(r+k)*(r+k)+z+d)
    return strict,probe

def complement_probe(R,W,coords,*,scale=None):
    R,W=_inputs(R,W,())
    if type(coords)is not tuple or tuple(sorted(set(coords)))!=coords or any(type(i)is not int or not 0<=i<W.shape[0]for i in coords):
        raise ValueError("explicit unambiguous coordinate subset")
    return _probe(R,W,coords,scale=scale)

def _probe(R,W,coords,*,scale=None):
    """Conservative numerical upper bound, not an exposed rank decision.

    Coordinate permutation/row elimination turns stacked [R;B_O] into
    [0,R_Z; I_O,0]. Elimination and inverse norms are bounded by
    1+||R_O|| <= ~2, so a wide singular-value guard around the strict
    threshold avoids classification differences. Ill-conditioned
    restricted rowspace also disables pruning. Residual nonzero counts
    only far beyond a conservative arithmetic/conditioning margin.
    The guard is empirical/forward-error conservative, not formal
    directed-rounding interval certification.
    """
    R,W=np.asarray(R,float),np.asarray(W,float);d,k=W.shape;r=len(R)
    observed=set(coords);z=np.asarray([i for i in range(d)if i not in observed],dtype=int);m=len(coords)
    _,workspace=_workspace(d,r,k,m,len(z))
    if not len(z):return ComplementProbe(k,0,None,(),0.,workspace)
    scale=max(1.,float(np.linalg.norm(W,ord=2)))if scale is None else scale
    eps=np.finfo(float).eps
    # Strict stacked SVD threshold uses smax<=sqrt(2) for exact
    # row-orthonormal R and disjoint coordinate rows; use wider scale2.
    rank_tol=128*eps*max(d,r+m)*2.
    A=R[:,z].T;Wz=W[z]
    try:
        if r:
            s=np.linalg.svd(A,compute_uv=False)
            if np.any((s>=rank_tol/16)&(s<=rank_tol*16)):
                return ComplementProbe(k,0,"restricted_rank_boundary",(),0.,workspace)
            active=s>rank_tol*16
            smin=float(np.min(s[active]))if np.any(active)else 1.
            if smin<1e-7:
                return ComplementProbe(k,0,"restricted_ill_conditioned",(),0.,workspace)
        else:smin=1.
        # Stronger upper-rank witness without estimating a residual
        # projector: T=[R_Z.T, W_Z] = H + [0,L_Z], rank(H)<=r.
        # For original full-space residual L, restriction to Z cannot
        # increase its singular values. Weyl/Eckart-Young gives
        # sigma_(r+p)(T) <= sigma_p(L). Count only well-separated
        # nonzero augmented singulars beyond the known rank upper.
        T=np.concatenate((A,Wz),axis=1)
        sv=np.linalg.svd(T,compute_uv=False)
        guard=max(1e-12,4096*eps*max(d,r+m,k)*scale/max(smin,1e-12))
        if not np.isfinite(sv).all()or not np.isfinite(guard):
            return ComplementProbe(k,0,"nonfinite_augmented",(),0.,workspace)
        count=max(0,int(np.sum(sv>guard))-min(r,len(z)))
        return ComplementProbe(k-count,count,None,tuple(map(float,sv)),float(guard),workspace)
    except np.linalg.LinAlgError:
        return ComplementProbe(k,0,"linear_algebra",(),0.,workspace)

@dataclass(frozen=True)
class FastWitnessFrontier:
    lexicographic:tuple[WitnessSpanPlan,...]
    conditioned:tuple[WitnessSpanPlan,...]
    private_probes:int
    strict_solves:int
    pruned:int
    guarded_probes:int
    guarded_strict_solves:int
    max_private_probe_workspace:int
    max_strict_workspace:int
    fallback_reason:str|None=None
    fallback_full_solves:int=0
    execution_permitted:bool=field(default=False,init=False)

def witness_span_frontier_fast(R,W,blocks,budgets):
    R,W=_inputs(R,W,blocks);d,k=W.shape;r=len(R)
    if type(budgets)is not tuple or not budgets or any(type(b)is not int or not 0<=b<=d for b in budgets):
        raise ValueError("declared frontier budgets")
    choices=[]
    for n in range(len(blocks)+1):
        for ids in combinations(range(len(blocks)),n):
            cost=sum(len(blocks[i])for i in ids)
            if cost<=max(budgets):choices.append((cost,n,ids))
    choices.sort();best={};conditioned={};tests=strict=pruned=guarded=guarded_strict=0
    peak_probe=peak_strict=0;reached=None;scale=max(1.,float(np.linalg.norm(W,ord=2)))
    for cost,n,ids in choices:
        if reached is not None and cost>reached:break
        coords=tuple(sorted(j for i in ids for j in blocks[i]));tests+=1
        p=_probe(R,W,coords,scale=scale)
        peak_probe=max(peak_probe,p.logical_workspace_bytes);guarded+=p.guard_reason is not None
        # Even optimistic exact-rank upper can't improve or tie any
        # eligible budget -> no need to build strict candidate factors.
        upper_primary=(-p.upper_rank,cost,n)
        possible=[b for b in budgets if cost<=b and (b not in best or upper_primary<=best[b][0][:3])]
        if not possible:
            pruned+=1;continue
        N,s,tol,residual,known=_exact_coeff(R,W,coords);strict+=1;guarded_strict+=p.guard_reason is not None
        peak_strict=max(peak_strict,_workspace(d,r,k,cost,d-cost)[0])
        if N.shape[1]>p.upper_rank:
            # Defensive parity obstruction: do not produce a potentially
            # wrong plan if a tested upper estimate is contradicted.
            # Strict full frontier is the safe alternative.
            from .observed_span import witness_span_frontier_comparison
            a,b=witness_span_frontier_comparison(R,W,blocks,budgets)
            return FastWitnessFrontier(a,b,tests,strict,pruned,guarded,guarded_strict,peak_probe,peak_strict,
                                       "private_upper_contradiction",a[0].candidates_evaluated)
        primary=(-N.shape[1],cost,n)
        possible=[b for b in possible if b not in best or primary<=best[b][0][:3]]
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
    return FastWitnessFrontier(out[0],out[1],tests,strict,pruned,guarded,guarded_strict,peak_probe,peak_strict)

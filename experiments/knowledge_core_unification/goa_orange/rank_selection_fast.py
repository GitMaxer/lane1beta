"""Numerical-only accelerated rank/λ FIT-group cross-validation.

Use the same exact numeric family as strict selection, with contiguous
private factors and a shared-basis check at its construction per ridge fraction. Ephemeral
CV candidates are never published as maps or source permissions. Build
all selected final maps through original strict RankMap validation and
arithmetic. Nonfinite/invalid candidate or near-tie falls back to original.
"""
from __future__ import annotations

from dataclasses import dataclass,field
import numpy as np

from .reduced_rank_interspace import (
    FRACTIONS,RankSelection,_arrays,_check_rank_policy,_fit_family_arrays,
    fit_family,select_rank_family)


@dataclass(frozen=True)
class FastRankSelection:
    selection:RankSelection
    fallback_reason:str|None
    private_cv_candidates:int
    shared_basis_checks:int
    final_strict_maps:int
    execution_permitted:bool=field(default=False,init=False)


def _raw(P,Q,t,kind,k,f):
    # A private fold-scoring tuple, not a publishable map. The largest
    # SVD basis is validated at its construction in the shared numerical
    # family; every smaller Q (and isometric P) is a direct slice of it.
    P,Q,t=(np.ascontiguousarray(v,dtype="<f8")for v in (P,Q,t))
    r=Q.shape[0]
    if (P.ndim!=2 or Q.ndim!=2 or P.shape[1]!=r or t.shape!=(Q.shape[1],)
        or r>k or not np.isfinite(P).all()or not np.isfinite(t).all()):
        raise ValueError("private rank candidate invalid")
    return P,Q,t


def _basis_guard(P,Q):
    # Guard the common largest prefix BEFORE any private candidate is
    # scored. The shared _fit_family_arrays creates all smaller bases by
    # direct slice, so they inherit orthogonality and finiteness exactly.
    if not np.allclose(Q@Q.T,np.eye(len(Q)),rtol=0,atol=2e-10):
        raise ValueError("private target basis invalid")
    if P is not None and not np.allclose(P.T@P,np.eye(len(Q)),rtol=0,atol=2e-10):
        raise ValueError("private source basis invalid")


def _near_tie(values):
    if len(values)<2:
        return False
    a=np.sort(np.asarray(values,dtype=float))
    guard=512*np.finfo(np.float64).eps*max(1.,float(np.max(np.abs(a))))
    return bool(a[1]-a[0]<=guard)


def select_rank_family_fast(X,Y,groups,*,ranks=(2,4,6),fractions=FRACTIONS,kind="ridge"):
    """Same independent FIT-group folds and original strict final fit.

    No CAL/HELD access, no changing ranks/λ by runtime outcomes. If
    scoring decisions are numerically ambiguous, original strict selector
    adjudicates. Private factors generated as exact slices of a checked common basis;
    shape and finiteness checked; final exposed maps use
    complete original per-map validation.
    """
    x,y,g=_arrays(X,Y,groups)
    _check_rank_policy(x,y,ranks,fractions,kind)
    unique=sorted(set(g))
    if len(unique)<3:
        raise ValueError("three independent fit groups for selection")
    private=checks=0
    def fallback(reason):
        r=select_rank_family(x,y,g,ranks=ranks,fractions=fractions,kind=kind)
        return FastRankSelection(r,reason,private,checks,
                                 len(ranks)*len({m.fraction for m in r.per_rank}))
    losses={(k,f):[]for k in ranks for f in fractions}
    try:
        for group in unique:
            keep=g!=group
            fx,fy,fg=_arrays(x[keep],y[keep],g[keep])
            def guard(P,Q):
                nonlocal checks
                checks+=1
                _basis_guard(P,Q)
            maps=_fit_family_arrays(fx,fy,fg,ranks,fractions,kind,_raw,guard)
            private+=len(maps)
            held_x,held_y=x[~keep],y[~keep]
            for key,(P,Q,t)in maps.items():
                error=(held_x@P)@Q+t-held_y
                loss=float(np.mean(error**2))
                if not np.isfinite(loss):
                    return fallback("nonfinite_private_score")
                losses[key].append(loss)
    except (ValueError,np.linalg.LinAlgError,ArithmeticError):
        return fallback("invalid_private_candidate")
    best_fractions={};scored=[]
    for k in ranks:
        means=[float(np.mean(losses[k,f]))for f in fractions]
        if _near_tie(means):
            return fallback("near_lambda_tie")
        f=fractions[int(np.argmin(means))]
        best_fractions[k]=f
        a=np.asarray(losses[k,f])
        scored.append((k,float(f),float(np.mean(a)),float(np.std(a,ddof=1)/np.sqrt(len(a)))))
    if _near_tie([v[2]for v in scored]):
        return fallback("near_rank_tie")
    best=min(scored,key=lambda v:(v[2],v[0]))
    boundary=best[2]+best[3]
    guard=512*np.finfo(np.float64).eps*max(1.,abs(boundary),max(abs(v[2])for v in scored))
    if any(abs(v[2]-boundary)<=guard for v in scored):
        return fallback("near_compact_boundary")
    one_se=min((r for r in scored if r[2]<=boundary),key=lambda v:v[0])
    # Original strict map constructor and final weighted arithmetic,
    # including every selected rank/fraction family member exactly as before.
    selected=tuple(sorted(set(best_fractions.values())))
    full=fit_family(x,y,g,ranks=ranks,fractions=selected,kind=kind)
    maps=tuple(full[k,best_fractions[k]]for k in ranks)
    byrank={m.requested_rank:m for m in maps}
    result=RankSelection(maps,byrank[best[0]],byrank[one_se[0]],tuple(scored),len(unique))
    return FastRankSelection(result,None,private,checks,len(full))

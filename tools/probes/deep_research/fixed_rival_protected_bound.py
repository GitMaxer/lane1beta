"""Detached exact-real one-row/one-fixed-rival protected-column bound.

The only mutable column is target w. Require exact old-row scores Xw=Xw0
and ||w||²<=R². For one observed feature x and fixed rival v, the maximum
margin is x.Pw0 - x.v + sqrt((R²-||Pw0||²)|| (I-P)x ||²), where P is the
exact orthogonal projector onto row span X. No native score parity, rank,
full-vocab claim, model change, or feasibility of any multirow problem.
"""
from fractions import Fraction
from math import isqrt, isfinite

_MAX_WIDTH=1024
_MAX_ROWS=4
_MAX_BITS=32768
_ROOT_BITS=96
_ZERO=Fraction(0)


def _checked(v):
    if max(v.numerator.bit_length(),v.denominator.bit_length())>_MAX_BITS:
        raise ValueError("Exact rational complexity bound exceeded")
    return v


def _scalar(v):
    if type(v) not in (int,float,Fraction) or (type(v) is float and not isfinite(v)):
        raise ValueError("Finite exact real input required")
    # float means its exact binary value, never a decimal approximation.
    return _checked(Fraction(v))


def _vector(row,width):
    if type(row) is not tuple or len(row)!=width:
        raise ValueError("Exact bounded row geometry required")
    return tuple(_scalar(v) for v in row)


def _dot(a,b):
    s=_ZERO
    for x,y in zip(a,b,strict=True):
        s=_checked(s+_checked(x*y))
    return s


def _project(x,basis):
    p=[_ZERO]*len(x)
    for u,n in basis:
        a=_checked(_dot(x,u)/n)
        p=[_checked(v+_checked(a*w)) for v,w in zip(p,u,strict=True)]
    return tuple(p)


def _sub(a,b):
    return tuple(_checked(x-y) for x,y in zip(a,b,strict=True))


def _sqrt_bounds(q):
    n,d=q.numerator,q.denominator
    a,b=isqrt(n),isqrt(d)
    if a*a==n and b*b==d:
        s=Fraction(a,b)
        return s,s
    unit=1<<_ROOT_BITS
    k=isqrt((n<<(2*_ROOT_BITS))//d)
    return Fraction(k,unit),Fraction(k+1,unit)


def fixed_rival_protected_bound(read,source_target,fixed_rival,protected_rows,*,
                                norm_cap_squared,required_margin):
    """Bound one exact real margin with one unmodifiable rival.

    Each tuple coordinate is int, Fraction or exact binary float. At most four
    exact protected rows, no approximate rank truncation. Caller independently
    binds rows, target/rival, old source and cap to actual observations. This
    cannot be applied to nonzero old-logit tolerance as though it were exact
    or to a rounded native candidate without a separate outward error model.
    """
    if (type(read) is not tuple or not 1<=len(read)<=_MAX_WIDTH
            or type(protected_rows) is not tuple or len(protected_rows)>_MAX_ROWS):
        raise ValueError("Bounded exact source geometry required")
    d=len(read)
    x,w,v=(_vector(z,d) for z in (read,source_target,fixed_rival))
    cap,m=_scalar(norm_cap_squared),_scalar(required_margin)
    if cap<0 or m<0:
        raise ValueError("Nonnegative declared cap and margin required")
    basis=[]
    for row in protected_rows:
        u=_vector(row,d)
        u=_sub(u,_project(u,basis))
        n=_dot(u,u)
        if n:
            if any(_dot(u,a)!=0 for a,_ in basis):
                raise RuntimeError("Exact protected span orthogonality failure")
            basis.append((u,n))
    p=_project(w,basis)
    free=_sub(x,_project(x,basis))
    fixed_sq=_dot(p,p)
    free_sq=_dot(free,free)
    base=dict(protected_rank=len(basis),width=d,required_margin=m,
              norm_cap_squared=cap,protected_source_norm_squared=fixed_sq,
              residual_read_norm_squared=free_sq,fixed_rival_score=_dot(x,v),
              feasibility_claimed=False,execution_permitted=False)
    if cap<fixed_sq:
        return dict(base,status="CERTIFIED_CAP_INFEASIBLE",max_margin_lower=None,
                    max_margin_upper=None,certified_shortfall_lower=None)
    center=_checked(_dot(x,p)-base["fixed_rival_score"])
    extent_sq=_checked(_checked(cap-fixed_sq)*free_sq)
    lo,hi=_sqrt_bounds(extent_sq)
    lower,upper=_checked(center+lo),_checked(center+hi)
    gap=_checked(m-upper)
    return dict(base,status="CERTIFIED_MARGIN_INFEASIBLE" if gap>0 else "INCONCLUSIVE_NECESSARY_BOUND",
                max_margin_lower=lower,max_margin_upper=upper,
                certified_shortfall_lower=max(_ZERO,gap))

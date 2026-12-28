"""Exact-real detached support for coupled Frobenius and projected budgets.

For orthogonal G_f,G_p components with squared norms a,b, the support of
< G, delta > over ||delta|| <= R and ||P delta|| <= D is the maximum of
sqrt(a)*sqrt(R^2-t^2)+sqrt(b)*t, 0 <= t <= min(D,R).
The result encloses that relaxed support, not feasibility, native scores,
source-sphere equality, or source/owner authentication. All caller-supplied
values must be exact and correctly bound to their frozen problem.
"""
from fractions import Fraction
from math import isqrt

_MAX_BITS = 32768
_ROOT_BITS = 96


def _exact(value):
    if type(value) not in (int, Fraction):
        raise ValueError("Nonnegative bounded exact rational required")
    x = Fraction(value)
    if x < 0 or max(x.numerator.bit_length(), x.denominator.bit_length()) > _MAX_BITS:
        raise ValueError("Nonnegative bounded exact rational required")
    return x


def _sqrt_bounds(q):
    n,d = q.numerator,q.denominator
    rn,rd = isqrt(n),isqrt(d)
    if rn*rn == n and rd*rd == d:
        x = Fraction(rn,rd)
        return x,x
    unit = 1 << _ROOT_BITS
    k = isqrt((n << (2*_ROOT_BITS)) // d)
    return Fraction(k,unit), Fraction(k+1,unit)


def joint_ball_support(free_squared, protected_squared, radius, protected_drift):
    """Return rigorous rational lower/upper support brackets.

    Identical objective/budget units as the existing pairwise bound:
    free_squared = ||G_f||_F², protected_squared = ||G_p||_F², not norms.
    For the two-column role G=(g,-g), these are 2||gf||² and 2||gp||².
    Supports must use the same exact orthogonal projection and same delta
    budget. Tightening is for the ball intersection only; additional norm
    corridors restrict the feasible set further. Never claim feasibility.
    """
    a,b,R,D = map(_exact,(free_squared,protected_squared,radius,protected_drift))
    # Unconstrained optimum t*=R sqrt(b/(a+b)); compare squared exact
    # quantities to avoid computing an angle, quotient, or rounded threshold.
    active = D < R and D*D*(a+b) < R*R*b
    lo_a,hi_a = _sqrt_bounds(a)
    lo_b,hi_b = _sqrt_bounds(b)
    lo_total,hi_total = _sqrt_bounds(a+b)
    old_ball = R*hi_total
    old_split = R*hi_a + D*hi_b
    if active:
        free_lo,free_hi = _sqrt_bounds((R*R-D*D)*a)
        lo,hi = free_lo+D*lo_b, free_hi+D*hi_b
    else:
        lo,hi = R*lo_total, old_ball
    # All three are independently sound uppers. Combining the rounded
    # brackets cannot weaken the prior upper due to differing root scaling.
    upper = min(hi,old_ball,old_split)
    if lo > upper:
        raise RuntimeError("Inconsistent outward rational support bounds")
    return dict(support_lower=lo, support_upper=upper, joint_formula_upper=hi,
                previous_ball_upper=old_ball, previous_split_upper=old_split,
                previous_best_upper=min(old_ball,old_split),
                projected_constraint_active=active,
                execution_permitted=False, feasibility_claimed=False)

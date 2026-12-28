"""Detached two-column necessary bound using each measured nonunit source norm.

This is the support-only part of historical CAM role sphere d58bd61, not its
candidate search. On exact real arithmetic of recorded rounded feature/weight
values, check a caller-supplied nonnegative simplex witness for the two fixed
columns. The declared final norm corridors, Frobenius change radius and
optional Frobenius projection drift onto an exact old-row span constrain the
same two columns. No fitting, full-vocabulary scan, native/physical score claim,
source-owner attestation, candidate installation or feasibility conclusion.

All dot products and span projections are exact rational. Square roots get
outward rational brackets, not heuristic float padding. Returning a positive
shortfall proves only that the declared *pairwise* inequalities cannot all
hold under these real-arithmetic constraints. A nonpositive shortfall is
inconclusive. Caller must independently bind event rows, target mapping,
measured source-column identity, allowed corridors and protected row scope.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import math
import numpy as np

_MAX_WIDTH = 1024
_MAX_ROWS = 64
# Small exact reference only. Arbitrary large old-span SVD is not substituted.
_MAX_PROTECTED = 4
_MAX_ABS = 1e8
_MAX_BITS = 32768
_ROOT_BITS = 96
_ZERO = Fraction(0)


def _checked(v: Fraction) -> Fraction:
    if max(v.numerator.bit_length(), v.denominator.bit_length()) > _MAX_BITS:
        raise ValueError('exact rational complexity bound exceeded')
    return v


def _scalar(v, name, *, positive=False):
    if (type(v) not in (int, float) or not 0 <= v <= _MAX_ABS
            or (positive and v == 0)):
        raise ValueError(f'invalid {name}')
    # Range comparison also rejects NaN, infinity and huge Python integers.
    return Fraction(v)


def _float_array(a, name, dims):
    if (type(a) is not np.ndarray or a.dtype not in (np.dtype('float32'), np.dtype('float64'))
            or a.ndim != len(dims) or any(x is not None and x != y for x, y in zip(dims, a.shape))):
        raise ValueError(f'invalid {name} geometry or dtype')
    # Geometry is bounded by caller before any elementwise validation/allocation.
    if not np.isfinite(a).all() or np.any(np.abs(a) > _MAX_ABS):
        raise ValueError(f'invalid finite bounded {name}')


def _array_identity(a):
    # Detached input receipt only, not a native owner hash. Logical ordered
    # bytes distinguish dtype, shape, signed zeros and measured column order.
    if a is None:
        return None
    h = hashlib.sha256(b'cam.measured-source-sphere.array.v1\0')
    h.update(str((a.dtype.str, a.shape)).encode('ascii') + b'\0')
    h.update(a.tobytes(order='C'))
    return h.hexdigest()


def _v(row):
    return tuple(Fraction(float(x)) for x in row)


def _dot(a, b):
    total = _ZERO
    for x, y in zip(a, b):
        total = _checked(total + _checked(x * y))
    return total


def _sqrt_bracket(s: Fraction):
    """Return exact rational lower/upper for sqrt(s), including exact squares."""
    _checked(s)
    if s < 0:
        raise ValueError('negative squared norm')
    n, d = s.numerator, s.denominator
    rn, rd = math.isqrt(n), math.isqrt(d)
    if rn * rn == n and rd * rd == d:
        exact = Fraction(rn, rd)
        return exact, exact
    unit = 1 << _ROOT_BITS
    lo = math.isqrt((n << (2 * _ROOT_BITS)) // d)
    return Fraction(lo, unit), Fraction(lo + 1, unit)


def _project(v, basis):
    p = [_ZERO] * len(v)
    for u, square in basis:
        coefficient = _checked(_dot(v, u) / square)
        p = [_checked(x + _checked(coefficient * y)) for x, y in zip(p, u)]
    return tuple(p)


def _sub(a, b):
    return tuple(_checked(x-y) for x, y in zip(a, b))


def _basis(rows):
    """Exact orthogonal, unnormalized basis; no floating rank threshold."""
    out = []
    if rows is not None:
        for row in rows:
            x = _v(row)
            residual = _sub(x, _project(x, out))
            square = _dot(residual, residual)
            if square != 0:
                # Explicit exact check rather than trust an approximate rank.
                if any(_dot(residual, u) != 0 for u, _ in out):
                    raise RuntimeError('exact protected span orthogonality failure')
                out.append((residual, square))
    return out


def measured_source_sphere_bound(features, labels, source_columns, weights, *,
                                 column_ids, required_margin, radius,
                                 norm_tolerances=(0., 0.), protected_rows=None,
                                 protected_drift=0.):
    """Verify one explicit necessary bound, without changing any input.

    ``features`` (n,d), ``source_columns`` (d,2), optional ``protected_rows``
    (0..4,d) are bounded native rounded FP32/64 values; ``labels`` int64 ±1
    correspond to the two explicitly ordered ``column_ids``.  ``weights`` is
    an exact tuple of nonnegative Python integers (not all zero), normalized
    by their exact sum; no tolerance-based simplex sum admission.  Source
    columns must be nonzero.  Each final column norm can differ from its own
    measured source norm by the corresponding nonnegative absolute tolerance.
    Radius is ||delta||_F across the two columns; protected_drift is ||P delta||_F
    where P is the exact orthogonal projector onto the protected row span.
    This is not a bound on per-row logits or on arbitrary W/E/T/physics changes.

    Returns exact Fraction supports/gap and rigorous enclosing norm brackets.
    No ``feasible`` status, optimizer, native import, output score or mutable W.
    ``INCONCLUSIVE_NECESSARY_BOUND`` never means a valid candidate exists.
    A caller whose protection has >4 rows or whose exact rational work exceeds
    the explicit bit bound must abstain, not silently truncate the source span.
    """
    if (type(features) is not np.ndarray or features.ndim != 2
            or not 2 <= features.shape[0] <= _MAX_ROWS
            or not 1 <= features.shape[1] <= _MAX_WIDTH):
        raise ValueError('invalid bounded feature rows')
    n, d = features.shape
    _float_array(features, 'features', (n, d))
    _float_array(source_columns, 'measured source columns', (d, 2))
    if (type(labels) is not np.ndarray or labels.dtype != np.int64 or labels.shape != (n,)
            or set(labels.tolist()) != {-1, 1}):
        raise ValueError('both independently declared role labels required')
    if (type(column_ids) is not tuple or len(column_ids) != 2
            or any(type(c) is not int or not 0 <= c < 50257 for c in column_ids)
            or column_ids[0] == column_ids[1]):
        raise ValueError('two distinct ordered column IDs required')
    if (type(weights) is not tuple or len(weights) != n
            or any(type(w) is not int or not 0 <= w < (1 << 32) for w in weights)
            or sum(weights) == 0):
        raise ValueError('invalid exact nonnegative witness weights')
    if type(norm_tolerances) is not tuple or len(norm_tolerances) != 2:
        raise ValueError('two measured-norm tolerances required')
    tol = tuple(_scalar(t, 'individual norm tolerance') for t in norm_tolerances)
    margin = _scalar(required_margin, 'required margin', positive=True)
    rad = _scalar(radius, 'Frobenius radius')
    drift = _scalar(protected_drift, 'protected Frobenius drift')
    if protected_rows is not None:
        if (type(protected_rows) is not np.ndarray or protected_rows.ndim != 2
                or not 0 <= len(protected_rows) <= _MAX_PROTECTED):
            raise ValueError('invalid bounded exact protected-row count')
        _float_array(protected_rows, 'protected rows', (len(protected_rows), d))
    identity = dict(features=_array_identity(features), labels=_array_identity(labels),
                    source_columns=_array_identity(source_columns),
                    protected_rows=_array_identity(protected_rows))
    q = _basis(protected_rows)
    # Do not materialize n*d Python fractions: evaluate only the witness's
    # nonzero observations, one bounded feature row at a time.
    s = [_ZERO]*d;total=sum(weights)
    for i, wi in enumerate(weights):
        if wi:
            coefficient=Fraction(wi * int(labels[i]), total)
            s=[_checked(t + _checked(coefficient*x)) for t,x in zip(s,_v(features[i]))]
    g=tuple(s)
    gp=_project(g,q); gf=_sub(g,gp)
    W=tuple(_v(source_columns[:,j]) for j in range(2))
    Wp=tuple(_project(w,q) for w in W); Wf=tuple(_sub(w,p) for w,p in zip(W,Wp))
    norms=tuple(_sqrt_bracket(_dot(w,w)) for w in W)
    if any(_dot(w,w)==0 for w in W):
        raise ValueError('zero source column: measured nonzero corridor required')
    fixed_norms=tuple(_sqrt_bracket(_dot(p,p)) for p in Wp)
    # Since ||P delta_j|| <= global drift, a final column's protected length
    # is >= max(0, ||P w_j||-drift). Using upper total and lower fixed
    # lengths yields a conservative *individual* bound on final free length.
    free_caps=[]
    for j in range(2):
        fixed_lower=max(_ZERO,fixed_norms[j][0]-drift)
        cap_sq=_checked(_checked((norms[j][1]+tol[j])**2)-_checked(fixed_lower**2))
        free_caps.append(_sqrt_bracket(cap_sq)[1])
    gp_sq,gf_sq,g_sq=_dot(gp,gp),_dot(gf,gf),_dot(g,g)
    # G=(g,-g). Frobenius support radius times ||G|| and protected
    # inner product drift times sqrt(2)||Pg||. The source sphere support
    # is translated around the *measured* W, not common unit caps.
    protected_support=_checked(drift*_sqrt_bracket(2*gp_sq)[1])
    ball=_checked(rad*_sqrt_bracket(2*g_sq)[1])
    pball=_checked(rad*_sqrt_bracket(2*gf_sq)[1]+protected_support)
    sphere=_checked(_checked(sum(free_caps)*_sqrt_bracket(gf_sq)[1])
                    -_dot(gf,_sub(Wf[0],Wf[1]))+protected_support)
    bounds={'frobenius_ball':ball,'protected_ball':pball,'measured_source_sphere':sphere}
    if min(bounds.values()) < 0:
        raise RuntimeError('invalid upper support on corridor containing original source')
    selected=min(bounds,key=bounds.get); upper=bounds[selected]
    if identity != dict(features=_array_identity(features), labels=_array_identity(labels),
                         source_columns=_array_identity(source_columns),
                         protected_rows=_array_identity(protected_rows)):
        raise ValueError('detached source arrays changed during bound evaluation')
    deficit=_checked(margin-_dot(g,_sub(W[0],W[1])))
    gap=_checked(deficit-upper)
    return dict(status='CERTIFIED_PAIRWISE_INFEASIBLE' if gap > 0 else 'INCONCLUSIVE_NECESSARY_BOUND',
                column_ids=column_ids,rows=n,width=d,protected_rank=len(q),input_array_sha256=identity,
                required_margin=margin,declared_radius=rad,individual_norm_tolerances=tol,declared_protected_drift=drift,
                simplex_weights=tuple(Fraction(w,total) for w in weights),
                measured_norm_brackets=norms,measured_protected_norm_brackets=fixed_norms,
                individual_free_norm_upper=tuple(free_caps),
                weighted_signed_feature_squared_norm=g_sq,weighted_deficit=deficit,
                support_upper_bounds=bounds,selected_support=selected,upper_support=upper,
                gap_lower=gap,certified_shortfall_lower=max(_ZERO,gap),
                release_permitted=False,feasibility_claimed=False)

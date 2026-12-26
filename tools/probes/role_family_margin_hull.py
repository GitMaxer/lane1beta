"""Wave33 diagnostic: two-role common-margin ceiling across observed families.

Only fixed captured decoder inputs with independently unambiguous two-label
supervision. No native weights, inference changes, materialization or release.
Projection-free minimum-norm convex hull solver, with numerical witness
checks (not an interval-arithmetic proof).
"""
from __future__ import annotations

import math
import numpy as np


def role_family_margin_hull(features, labels, *, required_margin=.1,
                            column_norm_cap=1., max_iterations=256,
                            relative_gap=1e-10,
                            unambiguous_targets_declared=False):
    """Bound max min signed margin for one declared two-target contrast.

    Labels 1 and -1 denote two fixed actual token columns. Supply unambiguous
    eventful native post-axis input observations and hold the readout fixed;
    the result is an ideal column-ball relaxation over those observations.
    """
    if unambiguous_targets_declared is not True:
        raise ValueError('independent unambiguous contrast labels required')
    a=np.asarray(features,dtype=np.float64);labels=np.asarray(labels)
    if (a.ndim!=2 or not a.shape[0] or not a.shape[1] or
            a.shape[0]>4096 or a.shape[1]>4096 or a.size>2_000_000 or
            not np.isfinite(a).all() or labels.shape!=(len(a),) or
            labels.dtype.kind not in 'iu' or set(labels.tolist())!={-1,1} or
            type(max_iterations) is not int or not 1<=max_iterations<=4096 or
            type(required_margin) not in (int,float) or
            not math.isfinite(required_margin) or not 0<required_margin<=1e12 or
            type(column_norm_cap) not in (int,float) or
            not math.isfinite(column_norm_cap) or not 1e-8<=column_norm_cap<=1e4 or
            type(relative_gap) not in (int,float) or
            not math.isfinite(relative_gap) or not 1e-15<=relative_gap<=.1):
        raise ValueError('invalid bounded common-margin geometry')
    scale=float(np.max(np.abs(a)))
    if scale and not 1e-12<=scale<=1e8:
        raise ValueError('feature scale outside explicitly bounded diagnostic domain')
    scale=scale or 1.
    z=(a/scale)*labels[:,None]
    n,d=z.shape
    alpha=np.zeros(n);alpha[int(np.argmin(np.sum(z*z,axis=1)))]=1.
    trace=[]
    for iteration in range(max_iterations):
        # Reconstruct the feasible convex combination, not a drifted cached q.
        q=alpha@z
        dots=z@q; norm_sq=float(q@q)
        j=int(np.argmin(dots))
        gap=max(0.,norm_sq-float(dots[j]))
        trace.append(gap)
        if gap<=relative_gap:
            break
        direction=z[j]-q;den=float(direction@direction)
        if den==0:break
        step=max(0.,min(1.,gap/den))
        alpha*=1-step;alpha[j]+=step
        alpha/=alpha.sum()
    # Independent materialized witness verification in original observations
    # (scaled only to keep FP64 representable). No convergence claim from the
    # inner loop alone. Any valid simplex point gives a dual upper bound.
    if not np.isfinite(alpha).all() or np.any(alpha<0) or not math.isclose(float(alpha.sum()),1.,abs_tol=1e-12):
        raise RuntimeError('invalid convex-combination witness')
    q=alpha@z;qnorm=float(np.linalg.norm(q))
    final_gap=max(0.,float(q@q)-float((z@q).min()))
    radius=2.*column_norm_cap
    proposed=radius*q/qnorm if qnorm else np.zeros(d)
    if float(np.linalg.norm(proposed))>radius*(1+1e-12):
        raise RuntimeError('invalid relaxed column-difference witness')
    margins=(z@proposed)*scale
    lower=float(margins.min())
    if lower<0:
        proposed=np.zeros(d);lower=0.
    upper=radius*qnorm*scale
    # Coarse numerical guard for normalized, bounded arithmetic; not formal
    # floating-point interval proof. Near boundaries remain inconclusive.
    numerical_guard=radius*scale*np.finfo(float).eps*32*(n+d+16)*math.sqrt(d)
    lo=max(0.,lower-numerical_guard);hi=upper+numerical_guard
    if not all(math.isfinite(x) for x in (lower,upper,lo,hi)) or lo>hi:
        raise RuntimeError('inconsistent finite common-margin bounds')
    status=('PAIR_BALL_INFEASIBLE_AT_REQUIRED_MARGIN' if hi<required_margin
            else 'PAIR_BALL_MARGIN_WITNESS' if lo>=required_margin
            else 'INCONCLUSIVE_NUMERICAL_GAP')
    return {
        'status':status,'positions':n,'dimensions':d,
        'column_norm_cap':float(column_norm_cap),
        'required_margin':float(required_margin),'relaxed_lower_bound':lo,
        'relaxed_upper_bound':hi,'numerical_guard':float(numerical_guard),
        'unbuffered_lower_bound':lower,'unbuffered_upper_bound':upper,
        'gap':hi-lo,'iterations':len(trace),'final_fw_gap_normalized':final_gap,
        'support':[{'position_index':int(i),'weight':float(alpha[i])}
                   for i in np.flatnonzero(alpha)],
        'relaxed_column_difference':proposed.tolist(),
        'full_vocabulary_verified':False,'materialization_verified':False,
        'native_transfer_claimed':False,'release_permitted':False,
        'provenance':'caller declared eventful unambiguous two-target fixed features; numerical convex witness',
    }

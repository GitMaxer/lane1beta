"""Wave35 offline calibration of a fixed ResponseTwin intervention grid.

One score per independently exchangeable semantic/trajectory family. No
training, native calls, interventions, slot materialization, release or
adaptive choice from reserve outcomes. Caller must pin all receipts/protocols.
"""
from __future__ import annotations

import math
from decimal import Decimal, ROUND_CEILING
import numpy as np


def response_twin_envelope(cal_pred, cal_actual, cal_families, reserve_pred,
                           reserve_families, *, training_families,
                           candidate_ids, metric_ids, scales, anchor_sha256,
                           protocol_sha256, surrogate_sha256,
                           alpha=.1, exchangeable_families_declared=False,
                           grid_predeclared=False, reserve_actual=None):
    """Family-level simultaneous predictive residual envelope.

    Arrays [families, predeclared candidate, metric], all finite, observed
    and complete. Use actual native receipts, not duplicated positions.
    Scales/grid/twin are fixed from training before calibration. Marginal
    simultaneous family coverage relies on exchangeability, not verified here.
    """
    if exchangeable_families_declared is not True or grid_predeclared is not True:
        raise ValueError("fixed grid and independent exchangeable families must be declared")
    for sha in (anchor_sha256,protocol_sha256,surrogate_sha256):
        if not isinstance(sha,str) or len(sha)!=64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("explicit exact anchor, protocol and surrogate hashes required")
    def ids(values,name,limit):
        out=list(values)
        if not out or len(out)>limit or any(not isinstance(v,str) or not v for v in out) or len(out)!=len(set(out)):
            raise ValueError(f"{name} must be unique nonempty bounded identities")
        return out
    train=ids(training_families,"training families",100_000)
    cf=ids(cal_families,"calibration families",4096)
    rf=ids(reserve_families,"reserve families",4096)
    if set(train)&set(cf) or set(train)&set(rf) or set(cf)&set(rf):
        raise ValueError("training/calibration/reserve family overlap")
    c=ids(candidate_ids,"predeclared candidate grid",128)
    m=ids(metric_ids,"metric identities",128)
    scale=np.asarray(scales,dtype=np.float64)
    if (scale.shape!=(len(m),) or not np.isfinite(scale).all() or
            np.any(scale<1e-12) or np.any(scale>1e8) or
            type(alpha) not in (int,float) or not math.isfinite(alpha) or not 0<alpha<1):
        raise ValueError("valid fixed training scales and risk level required")
    def matrix(a,n,label):
        x=np.asarray(a,dtype=np.float64)
        if x.shape!=(n,len(c),len(m)) or x.size>2_000_000 or not np.isfinite(x).all() or np.any(np.abs(x)>1e8):
            raise ValueError(f"invalid complete finite bounded {label}")
        return x
    cp=matrix(cal_pred,len(cf),"calibration predictions")
    ca=matrix(cal_actual,len(cf),"calibration native responses")
    rp=matrix(reserve_pred,len(rf),"reserve predictions")
    ra=None if reserve_actual is None else matrix(reserve_actual,len(rf),"reserve native responses")
    scores=(np.abs(ca-cp)/scale).max(axis=(1,2))
    n=len(scores)
    # Decimal(str(alpha)) avoids an erroneous ceiling at integer boundaries.
    rank=int((Decimal(n+1)*(1-Decimal(str(alpha)))).to_integral_value(rounding=ROUND_CEILING))
    result=dict(status="UNBOUNDED_INSUFFICIENT_CALIBRATION_FAMILIES" if rank>n else "OBSERVATIONAL_FAMILY_ENVELOPE",
                alpha=float(alpha),calibration_family_count=n,reserve_family_count=len(rf),
                training_family_count=len(train),candidate_ids=c,metric_ids=m,scales=scale.tolist(),
                order_statistic_rank=rank,anchor_sha256=anchor_sha256,
                protocol_sha256=protocol_sha256,surrogate_sha256=surrogate_sha256,
                coverage_scope="all fixed candidates and metrics within one exchangeable new family; marginal across families",
                exchangeability_verified=False,causal_transfer_claimed=False,release_permitted=False,
                radius=None,lower=None,upper=None,reserve_covered_count=None,
                nominal_rank_coverage=None)
    if rank>n:return result
    radius=float(np.partition(scores,rank-1)[rank-1])
    widths=radius*scale
    lower=np.nextafter(rp-widths,-np.inf)
    upper=np.nextafter(rp+widths,np.inf)
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("unrepresentable envelope bounds")
    covered=None if ra is None else np.all((ra>=lower)&(ra<=upper),axis=(1,2))
    result.update(radius=radius, lower=lower.tolist(), upper=upper.tolist(),
                  nominal_rank_coverage=rank/(n+1),
                  reserve_covered_count=None if covered is None else int(covered.sum()),
                  reserve_observed_coverage=None if covered is None else float(covered.mean()))
    return result

"""Wave64: bounded, post-first mass allocation and same-class capacity ranking.

All mass is native slow-weight L1 at a physical replay admission or prewrite
preview. A forecast does not guarantee future tags, slots or energy.
"""
import math
from .replay_mass import bounded_capture_factor, MASS_TOL

SUPPORT_SHARE={"capacity_post":0., "adaptive_post":.5}


def _nonnegative(*values):
    if any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in values):
        raise ValueError("Invalid contact capacity")


def split_capacity(post, full, allowance, share):
    """Read-only pre-scan forecast: post first, at most share of allowance as support."""
    _nonnegative(post,full,allowance,share)
    if post>full+MASS_TOL or share not in SUPPORT_SHARE.values():
        raise ValueError("Invalid post/contact capacity evidence")
    p=min(allowance,post)
    support=min(max(0.,full-post),max(0.,allowance-p),share*allowance)
    return p,support


def rank_capacity(order, opportunities, post_l1, *, allowance, slots, positives, distinct_counts, share):
    """Reuse Wave61's same-cohort/lane/debt group. No borrowing or priority writes."""
    from .replay_capacity import capacity_order
    if len(opportunities)!=len(post_l1):
        raise ValueError("Missing physical contact capacity")
    rows=[]
    for src,post in zip(opportunities,post_l1,strict=True):
        full=src["predicted_l1"]
        if src["cohort"]=="carried":
            if post is not None: raise ValueError("Carried contact has no post evidence")
            p,s=None,None
            mass=min(full,allowance)
        else:
            p,s=split_capacity(post,full,allowance,share)
            mass=p+s
        rows.append({**src,"predicted_l1":mass,
                     "status":"positive" if mass>0 else "no_capacity",
                     "post_forecast_l1":p,"support_forecast_l1":s})
    ranked,receipt=capacity_order(order,rows,positives,distinct_counts,
        remaining=allowance,slots=slots,mode="strict",debt=0)
    selected=receipt["selected_index"]
    return ranked, {**receipt,"support_share":share,
                    "forecast_allowance_l1":allowance,
                    "selected_post_forecast_l1":rows[selected]["post_forecast_l1"] if selected is not None else None,
                    "selected_support_forecast_l1":rows[selected]["support_forecast_l1"] if selected is not None else None},rows


def plan_split(post_preview, support_preview, native_factor, remaining, share):
    """Exact post-cortical prewrite cap on disjoint masks.

    Post capture receives priority over *all* support. Support is limited by
    remaining deficit and a fixed fraction of this actual released allowance.
    Even when post capacity is zero, no unrestricted fallback is performed.
    """
    _nonnegative(native_factor,remaining,share)
    if native_factor>1 or share not in SUPPORT_SHARE.values():
        raise ValueError("Invalid split budget")
    post_native=post_preview(native_factor); support_native=support_preview(native_factor)
    _nonnegative(post_native,support_native)
    pf,p=bounded_capture_factor(post_preview,native_factor,remaining)
    support_cap=min(max(0.,remaining-p),remaining*share) if post_native<remaining-MASS_TOL else 0.
    sf,s=bounded_capture_factor(support_preview,native_factor,support_cap) if support_cap>0 else (0.,0.)
    if p+s>remaining+MASS_TOL or s>support_cap+MASS_TOL or s>0 and pf!=native_factor:
        raise RuntimeError("Contact split exceeded local budget or post priority")
    return {"remaining_l1":remaining,"support_share":share,"support_cap_l1":support_cap,
            "native_factor":native_factor,"post_native_l1":post_native,"support_native_l1":support_native,
            "post_factor":pf,"support_factor":sf,"post_predicted_l1":p,"support_predicted_l1":s,
            "predicted_l1":p+s,"factor":max(pf,sf)}

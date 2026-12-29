"""Wave65: post-only competition and actual-fresh-mass support limits.

The post partition is backed by the pinned Wave63 physical receipt. Support
never qualifies a candidate, enters the lead forecast or subsidizes an event
with zero representable post transfer. The ledger contains actual writes in
this exclusive replay scope only; carried mass is not collateral.
"""
import math
from .contact_allocation import plan_split, rank_capacity
from .replay_mass import bounded_capture_factor, MASS_TOL

MODE = "specificity_post"
SUPPORT_FRACTION = .25
LOCAL_SHARE = .5
# Preview and realized reductions may differ by MASS_TOL on each partition.
# Leave room for both errors rather than granting an absolute tolerance on a
# ratio of tiny actual masses (which could admit a support-only micro-write).
ROUNDING_RESERVE = 2*MASS_TOL
LEDGER_TOL = 1e-12


def _validate_mass(*values):
    if any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in values):
        raise ValueError("Invalid specificity mass evidence")


def _support_per_post():
    return SUPPORT_FRACTION/(1-SUPPORT_FRACTION)


def rank_post_priority(order, opportunities, post_l1, *, allowance, slots, positives, distinct_counts):
    """Same-class Wave64 strict ranking. Support is excluded even from lead."""
    ranked,receipt,rows=rank_capacity(order,opportunities,post_l1,
        allowance=allowance,slots=slots,positives=positives,
        distinct_counts=distinct_counts,share=0.)
    return ranked,{**receipt,"ranking_basis":"post_only_fresh",
                   "support_fraction_limit":SUPPORT_FRACTION},rows


def plan_specificity_split(post_preview, support_preview, native_factor, remaining,
                           *, prior_post, prior_support):
    """Post first; bound support by local, per-capture AND cumulative mass."""
    _validate_mass(prior_post,prior_support)
    ratio=_support_per_post()
    if prior_support>ratio*prior_post+LEDGER_TOL:
        raise ValueError("Invalid cumulative fresh specificity ledger")
    plan=plan_split(post_preview,support_preview,native_factor,remaining,0.)
    p=plan["post_predicted_l1"]
    # No support without real representable post transfer, even if prior
    # credit is plentiful. No displacement of post or borrowing carried L1.
    deficit=max(0.,remaining-p)
    cumulative=max(0.,ratio*(prior_post+p)-prior_support)
    capture_limit=ratio*p
    cap=max(0.,min(deficit,remaining*LOCAL_SHARE,capture_limit,cumulative)-ROUNDING_RESERVE) if (
        p>0 and plan["post_native_l1"]<remaining-MASS_TOL) else 0.
    sf,s=bounded_capture_factor(support_preview,native_factor,cap) if cap>0 else (0.,0.)
    if p+s>remaining+MASS_TOL or s>cap+MASS_TOL or s>0 and plan["post_factor"]!=native_factor:
        raise RuntimeError("Specificity split violated post priority")
    return {**plan,"support_share":LOCAL_SHARE,"support_cap_l1":cap,
            "support_factor":sf,"support_predicted_l1":s,
            "predicted_l1":p+s,"factor":max(plan["post_factor"],sf),
            "specificity":{"support_fraction_limit":SUPPORT_FRACTION,
                "prior_post_l1":prior_post,"prior_support_l1":prior_support,
                "rounding_reserve_l1":ROUNDING_RESERVE,
                "capture_support_cap_l1":capture_limit,"cumulative_support_cap_l1":cumulative,
                "reason":"zero_post_abstain" if p==0 else
                    "post_filled_allowance" if plan["post_native_l1"]>=remaining-MASS_TOL else
                    "support_bounded" if s>0 else "no_representable_support"}}


def settle_specificity(receipt, actual_post, actual_support, *, prior_post, prior_support):
    """Reconcile the physical partition receipts, not analogue forecast debt."""
    _validate_mass(actual_post,actual_support,prior_post,prior_support)
    if receipt["prior_post_l1"]!=prior_post or receipt["prior_support_l1"]!=prior_support:
        raise RuntimeError("Stale specificity ledger")
    ratio=_support_per_post()
    p=prior_post+actual_post; s=prior_support+actual_support
    if (actual_post==0 and actual_support!=0 or
            actual_support>ratio*actual_post+LEDGER_TOL or s>ratio*p+LEDGER_TOL):
        raise RuntimeError("Actual fresh specificity limit violated")
    return {**receipt,"post_after_l1":p,"support_after_l1":s,
            "support_fraction_after":s/(p+s) if p+s else 0.}

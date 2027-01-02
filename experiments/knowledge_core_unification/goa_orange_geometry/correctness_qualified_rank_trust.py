"""Research qualification of observed old paired ranking credit."""
import numpy as np
from .local_contrastive_revision import ranks
from .source_zone_rank_trust import fit_caps
from .predictive_geometry_uncertainty import group_weights
def qualified_old(inv,base,old):
    old=np.asarray(old,bool)
    if old.shape!=(len(inv.x),)or base.shape!=inv.mask.shape or not np.isfinite(base).all():raise ValueError("finite explicit paired score inventory")
    # Pessimistic rank counts all equal scores, so only unique observed winner passes.
    return old&(ranks(inv,base)==1)
def fit_qualified(inv,base,delta,zone,old,new,trust,k=3):
    q=qualified_old(inv,base,old)
    return fit_caps(inv,base,delta,zone,q,new,trust,k)
def retention(inv,base,after,old):
    old=np.asarray(old,bool);prior=qualified_old(inv,base,old);correct=qualified_old(inv,after,old)
    failed=old&~prior;kept=prior&correct;lost=prior&~correct;fixed=failed&correct
    def rate(m,n):
        return float(group_weights(inv.actor[m])@n[m])if m.any()else None
    return dict(old=int(old.sum()),prior_correct=int(prior.sum()),prior_wrong=int(failed.sum()),retained=int(kept.sum()),lost=int(lost.sum()),corrected=int(fixed.sum()),
       retained_fraction=float(kept.sum()/prior.sum())if prior.any()else None,retained_actor_fraction=rate(prior,kept),
       correction_fraction=float(fixed.sum()/failed.sum())if failed.any()else None,correction_actor_fraction=rate(failed,fixed))

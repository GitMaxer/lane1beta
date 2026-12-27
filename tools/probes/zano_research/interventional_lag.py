"""Wave40: a fail-closed intervention gate for Wave32 lag proposals.

A passive association is never a causal admission receipt. On independent
paired, randomized source perturbations, check a preselected lag against all
other registered lags and an otherwise matched cut-path control. These are
offline experiment arrays, not authenticated native owner receipts. Caller
must own random assignment, pairing, replay/reset and path provenance.
"""
from dataclasses import dataclass
import math
import numpy as np
from .resonant_wiring import LagReceipt


@dataclass(frozen=True)
class InterventionReceipt:
    proposed_delay: int | None
    accepted: bool
    reason: str
    trials: int
    effect: float
    path_specific_effect: float
    competing_effect: float
    cut_leakage: float
    familywise_p_intact: float
    familywise_p_specific: float
    first_detected_delay: int | None
    first_arrival_matches_proposal: bool


def _matrix(value,shape):
    x=np.asarray(value)
    if x.dtype.kind not in "iuf" or x.shape!=shape:
        raise ValueError("paired response geometry")
    x=np.asarray(x,dtype=np.float64)
    if not np.isfinite(x).all() or np.any(abs(x)>8):
        raise ValueError("bounded response data")
    return x


def intervention_gate(observation, *, signs, delays, intact, intact_sham,
                      cut, cut_sham, assignment_seed, permutations=2047,
                      min_effect=.05, min_margin=.025, max_leakage=.2,
                      alpha=.01):
    """Test ONLY the previously chosen lag using unseen randomized trials.

    Differences are measured in a paired intact owner and matched path-cut
    owner, each against its own sham. A balanced sign-randomization max-stat
    test protects the full registered lag family under the sharp no-effect
    null. It is not a guarantee of no confounding if data were not randomly
    assigned or if path cutting changes unrelated dynamics.
    """
    if type(observation) is not LagReceipt:
        raise ValueError("passive lag receipt required")
    ds=tuple(delays)
    if (len(ds)<2 or len(ds)>64 or len(set(ds))!=len(ds)
            or any(type(d) is not int or not 1<=d<=64 for d in ds)
            or ds!=tuple(sorted(ds))):
        raise ValueError("registered candidate family")
    u=np.asarray(signs)
    if (u.ndim!=1 or u.dtype.kind not in "iuf" or not 64<=len(u)<=4096
            or len(u)%2 or not np.isin(u,(-1,1)).all() or u.sum()!=0):
        raise ValueError("balanced randomized signed perturbations")
    if (type(assignment_seed) is not int or not 0<=assignment_seed<2**32
            or type(permutations) is not int or not 255<=permutations<=8191
            or any(type(v) not in (int,float) or not math.isfinite(v)
                   for v in (min_effect,min_margin,max_leakage,alpha))
            or not 0<min_effect<=8 or not 0<min_margin<=8
            or not 0<=max_leakage<1 or not 0<alpha<=.05):
        raise ValueError("intervention configuration")
    shape=(len(u),len(ds))
    intact_delta=_matrix(intact,shape)-_matrix(intact_sham,shape)
    cut_delta=_matrix(cut,shape)-_matrix(cut_sham,shape)
    def refused(reason):
        return InterventionReceipt(observation.proposed_delay,False,reason,len(u),
                                   0.,0.,0.,0.,1.,1.,None,False)
    if not observation.accepted:return refused("passive_rejected")
    d=observation.proposed_delay
    if type(d) is not int or d not in ds or tuple(s.delay for s in observation.scores)!=ds:
        raise ValueError("intervention family differs from observational registration")
    j=ds.index(d)
    coefficient=observation.scores[j].coefficient
    if not math.isfinite(coefficient) or coefficient==0:
        return refused("missing_direction")
    # Direction is registered by the earlier observation, not selected here.
    direction=1. if coefficient>0 else -1.
    specific_delta=intact_delta-cut_delta
    actual_intact=u@intact_delta/len(u)
    actual_specific=u@specific_delta/len(u)
    actual_cut=u@cut_delta/len(u)
    effect=float(direction*actual_intact[j])
    specific=float(direction*actual_specific[j])
    competing=float(max(np.max(abs(np.delete(actual_intact,j))),
                        np.max(abs(np.delete(actual_specific,j)))))
    leak=float(np.max(abs(actual_cut)))
    # Randomly permute the original balanced allocation at each replicate.
    # Batch over permutations to keep worst-case allocation bounded.
    rng=np.random.default_rng(assignment_seed)
    counts=np.zeros((2,len(ds)),dtype=np.int64)
    for begin in range(0,permutations,128):
        b=min(128,permutations-begin)
        randomized=np.stack([rng.permutation(u) for _ in range(b)])
        for k,m,threshold in ((0,intact_delta,direction*actual_intact),
                              (1,specific_delta,direction*actual_specific)):
            null=np.max(abs(randomized@m/len(u)),axis=1)
            counts[k]+=np.count_nonzero(null[:,None]>=threshold[None,:],axis=0)
    probabilities=(1+counts)/(permutations+1)
    p,q=map(float,probabilities[:,j])
    # A recurrent receiver may have a direct early arrival followed by a
    # larger downstream/integrated peak. Report first *detectable*, not
    # necessarily first physical, arrival separately from the unique-lag gate.
    # This diagnostic cannot authorize retiming or rescue an ambiguous peak.
    onset=None
    for i,lag in enumerate(ds):
        a,b=direction*actual_intact[i],direction*actual_specific[i]
        if (min(a,b)>=min_effect and max(probabilities[:,i])<=alpha
                and leak<=max_leakage*a):
            onset=lag;break
    if min(effect,specific)<min_effect:reason="absent_interventional_effect"
    elif min(effect,specific)-competing<min_margin:reason="ambiguous_interventional_delay"
    elif leak>max_leakage*effect:reason="cut_path_leakage"
    elif max(p,q)>alpha:reason="randomization_not_significant"
    else:reason="accepted"
    return InterventionReceipt(d,reason=="accepted",reason,len(u),effect,specific,competing,leak,p,q,onset,onset==d)


def propose_interventional_delay(current,observation,evidence,*,enabled=False,minimum=1,maximum=64):
    """A bounded *offline* proposal. Never retime an emitted event or a live owner."""
    if (type(current) is not int or type(minimum) is not int or type(maximum) is not int
            or not 1<=minimum<=current<=maximum<=64 or type(enabled) is not bool
            or type(observation) is not LagReceipt or type(evidence) is not InterventionReceipt):
        raise ValueError("offline delay proposal contract")
    if not enabled or not observation.accepted or not evidence.accepted:
        return current
    d=observation.proposed_delay
    if type(d) is not int or evidence.proposed_delay!=d or not minimum<=d<=maximum:
        raise ValueError("mismatched proposal")
    return current+(d>current)-(d<current)

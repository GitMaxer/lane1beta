"""Experimental, label-free pre-Mesh shared-ancestry gain controls.

A measured fraction of rank support is not a causal decomposition of the
normalized semantic vector. The conservative lower bound is only a candidate
observable for calibration, not evidence that suppressing a cue helps.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Mapping
import math


def _unit(value,name):
    if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1:
        raise ValueError(f'invalid {name}')
    return float(value)


@dataclass(frozen=True)
class SharedCueControl:
    mode: str
    episodic_gain: float=1.
    tdr_gain: float=1.
    overlap_lambda: float=0.

    def __post_init__(self):
        e,t,l=(_unit(self.episodic_gain,'episodic_gain'),_unit(self.tdr_gain,'tdr_gain'),
               _unit(self.overlap_lambda,'overlap_lambda'))
        if self.mode=='factorial':
            if e not in (0.,1.) or t not in (0.,1.) or l!=0.:
                raise ValueError('factorial controls require binary source gains')
        elif self.mode=='overlap':
            if e!=1. or t!=1. or l not in (0.,.5,1.):
                raise ValueError('overlap control requires the fixed registered lambda grid')
        else:
            raise ValueError('unknown shared-cue control')


def shared_rank_mass(vote_owners,pool_support,rank_scores,episodic_trace,tdr_trace):
    """Bounds on TDR pre-normalization mixture mass with shared vote ancestry.

    The native TDR score contains additive rank support. Multiply its observed
    pool-C share by the actual retained normalized softmax mixture weight.
    For tied max-vote owners, all-shared is lower bound, any-shared upper.
    Unknown or malformed available ancestry abstains rather than imputing.
    """
    default={'status':'unobserved','lower':0.,'upper':0.}
    if not all(isinstance(x,Mapping) for x in (vote_owners,pool_support,rank_scores,episodic_trace,tdr_trace)):
        return default
    if not episodic_trace.get('context_nonzero') or not tdr_trace.get('context_nonzero'):
        return {'status':'no_joint_cue','lower':0.,'upper':0.}
    ep_tokens=episodic_trace.get('used_token_ids')
    tdr_tokens=tdr_trace.get('used_token_ids')
    weights=tdr_trace.get('used_token_weights')
    if not isinstance(ep_tokens,list) or not isinstance(tdr_tokens,list) or not isinstance(weights,Mapping):
        return default
    def owners_for(token):
        ids=vote_owners.get(token)
        if not isinstance(ids,(tuple,list)) or not ids or any(type(i) is not int or i<0 for i in ids):
            return None
        return set(ids)
    epi=set()
    for token in ep_tokens:
        roots=owners_for(token)
        if roots is None: return default
        epi|=roots
    lower=upper=total=0.
    if len(set(tdr_tokens))!=len(tdr_tokens) or set(weights)!=set(tdr_tokens):
        return default
    for token in tdr_tokens:
        weight=weights[token]
        if type(weight) not in (int,float) or not math.isfinite(weight) or not 0<weight<=1:
            return default
        total+=weight
        c=pool_support.get(token,0.)
        rank=rank_scores.get(token)
        if (type(c) not in (int,float) or type(rank) not in (int,float)
                or not math.isfinite(c) or not math.isfinite(rank) or c<0 or rank<=0 or c>rank+1e-10):
            return default
        if c==0: continue
        roots=owners_for(token)
        if roots is None: return default
        mass=weight*min(1.,c/rank)
        if roots<=epi: lower+=mass
        if roots&epi: upper+=mass
    if not math.isclose(total,1.,rel_tol=0,abs_tol=1e-5): return default
    return {'status':'measured_partial_support','lower':max(0.,min(1.,lower)),
            'upper':max(0.,min(1.,upper))}


def resolve_shared_control(control,ancestry):
    if type(control) is not SharedCueControl:
        raise ValueError('explicit shared-cue control required')
    mass=ancestry.get('shared_rank_mass') if isinstance(ancestry,Mapping) else None
    status=mass.get('status') if isinstance(mass,Mapping) else 'unobserved'
    lower=0.
    if status=='measured_partial_support':
        lower=_unit(mass.get('lower'),'shared rank mass lower')
        upper=_unit(mass.get('upper'),'shared rank mass upper')
        if upper<lower: raise ValueError('invalid rank mass interval')
    if control.mode=='factorial':
        e,t=control.episodic_gain,control.tdr_gain
    else:
        e,t=1.,1.-control.overlap_lambda*lower
    return {'mode':control.mode,'episodic_gain':e,'tdr_gain':t,'overlap_lambda':control.overlap_lambda,
            'shared_mass_status':status,'shared_mass_lower':lower,
            'applied':e!=1. or t!=1.,'decoder_logit_path':False,
            'execution_permitted':False,'release_permitted':False}


def shared_control_grid():
    """Fixed paired arms in the exact offline receipt order."""
    return (
        ('lambda0',SharedCueControl('overlap',overlap_lambda=0.)),
        ('lambda05',SharedCueControl('overlap',overlap_lambda=.5)),
        ('lambda1',SharedCueControl('overlap',overlap_lambda=1.)),
        ('e0t1',SharedCueControl('factorial',episodic_gain=0,tdr_gain=1)),
        ('e1t0',SharedCueControl('factorial',episodic_gain=1,tdr_gain=0)),
        ('e0t0',SharedCueControl('factorial',episodic_gain=0,tdr_gain=0)),
    )

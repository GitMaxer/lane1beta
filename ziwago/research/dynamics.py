"""Deep Research V E-H,J: isolated state transitions and budget proposals."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from .memory import array,scalar


def ordered_trace_step(state, interaction, event, left, right, *, alpha, beta):
    """Leaky antisymmetric interaction. Prior state is used before update."""
    s,z,x,p,q=array(state,1,'state'),array(interaction,1,'interaction'),array(event,1,'event'),array(left,2,'left'),array(right,2,'right')
    alpha,beta=scalar(alpha,'alpha',0,1),scalar(beta,'beta',0,1)
    if s.shape!=x.shape or p.shape!=q.shape or p.shape!=(len(z),len(s)): raise ValueError('trace geometry mismatch')
    new_s=alpha*s+x; new_z=beta*z+(p@s)*(q@x)-(p@x)*(q@s)
    if not np.isfinite(new_s).all() or not np.isfinite(new_z).all(): raise ValueError('nonfinite trace')
    return new_s,new_z


@dataclass(frozen=True)
class ReplayItem:
    episode_id: str
    family: str
    need: float
    gain: float
    cost_ticks: int
    novelty: float=0.
    retention_risk: float=0.
    valid_for_scope: bool=True


def replay_plan(items, budget_ticks, *, novelty_weight=0., risk_weight=0., family_floor=False):
    """Deterministic greedy plan only; not a replay, debit or optimal knapsack."""
    if type(budget_ticks) is not int or budget_ticks<0 or type(family_floor) is not bool: raise ValueError('invalid budget')
    nw,rw=scalar(novelty_weight,'novelty_weight',0),scalar(risk_weight,'risk_weight',0)
    seen=set(); eligible=[]; rejected=[]
    for item in items:
        if not isinstance(item,ReplayItem) or not item.episode_id or not item.family or item.episode_id in seen or type(item.cost_ticks) is not int or item.cost_ticks<1 or type(item.valid_for_scope) is not bool:
            raise ValueError('invalid/duplicate replay item')
        seen.add(item.episode_id)
        need,gain,novel,risk=[scalar(getattr(item,k),k,0) for k in ('need','gain','novelty','retention_risk')]
        priority=(need*gain+nw*novel+rw*risk)/item.cost_ticks
        if not math.isfinite(priority): raise ValueError('nonfinite priority')
        if not item.valid_for_scope: rejected.append(item.episode_id); continue
        if priority>0: eligible.append((priority,item))
    eligible.sort(key=lambda t:(-t[0],t[1].episode_id))
    remain=budget_ticks; chosen=[]; families=set()
    def admit(item):
        nonlocal remain
        if item.cost_ticks<=remain:
            chosen.append(item.episode_id); families.add(item.family); remain-=item.cost_ticks
    if family_floor:
        for _,item in eligible:
            if item.family not in families: admit(item)
    for _,item in eligible:
        if item.episode_id not in chosen: admit(item)
    return {'episode_ids':tuple(chosen),'scope_rejected':tuple(rejected),'planned_ticks':budget_ticks-remain,
            'unspent_ticks':remain,'execution_permitted':False}


def diffusive_credit_step(previous, mixing, feedback, eligibility, *, alpha, eta, mask=None):
    """Signed local propagation over caller-approved row-stochastic edges."""
    m,p,b,e=array(previous,1,'previous'),array(mixing,2,'mixing'),array(feedback,1,'feedback'),array(eligibility,2,'eligibility')
    alpha,eta=scalar(alpha,'alpha',0,1),scalar(eta,'eta',0)
    if p.shape!=(len(m),len(m)) or b.shape!=m.shape or len(e)!=len(m) or np.any(p<0) or not np.allclose(p.sum(1),1,atol=1e-12,rtol=0):
        raise ValueError('invalid graph/eligibility geometry')
    gate=np.ones_like(e) if mask is None else array(mask,2,'mask')
    if gate.shape!=e.shape or np.any(gate<0) or np.any(gate>1): raise ValueError('invalid budget mask')
    new=alpha*(p@m)+(1-alpha)*b
    delta=eta*new[:,None]*e*gate
    if not np.isfinite(new).all() or not np.isfinite(delta).all(): raise ValueError('nonfinite credit')
    return {'modulation':new,'delta':delta,'execution_permitted':False}


def verification_plan(expected_gain,expected_cost,*,cost_weight,max_ticks,remaining_ticks,observed,conflict):
    """One bounded decision to request verification (never advances a clock)."""
    gain,cost,cw=scalar(expected_gain,'expected_gain',0),scalar(expected_cost,'expected_cost',0),scalar(cost_weight,'cost_weight',0)
    if type(max_ticks) is not int or type(remaining_ticks) is not int or min(max_ticks,remaining_ticks)<0 or type(observed) is not bool or type(conflict) is not bool:
        raise ValueError('invalid verification receipt')
    ticks=min(max_ticks,remaining_ticks,math.ceil(cost))
    eligible=observed and conflict and ticks>0 and ticks>=math.ceil(cost) and gain>cw*cost
    return {'requested_ticks':ticks if eligible else 0,'reason':'expected_gain' if eligible else 'no_verified_budgeted_gain','execution_permitted':False}


def successor_step(psi, current_feature, successor, *, alpha,gamma, contiguous, same_scope):
    """TD successor feature proposal; neither factual inference nor graph write."""
    old,phi,nxt=array(psi,1,'psi'),array(current_feature,1,'feature'),array(successor,1,'successor')
    alpha,gamma=scalar(alpha,'alpha',0,1),scalar(gamma,'gamma',0,math.nextafter(1.,0.))
    if old.shape!=phi.shape or old.shape!=nxt.shape or type(contiguous) is not bool or type(same_scope) is not bool: raise ValueError('invalid transition receipt')
    if not contiguous or not same_scope: return {'state':old,'status':'unverified_transition','execution_permitted':False}
    result=old+alpha*(phi+gamma*nxt-old)
    if not np.isfinite(result).all(): raise ValueError('nonfinite successor')
    return {'state':result,'status':'shadow_proposal','execution_permitted':False}

"""FIT-only one-SE stability rules for observed sparse block selection.

Uses already computed whole-FIT-group CV losses. No additional candidate
fit, CAL/HELD labels or topology changes. Same input blocks/rank budget.
Consensus of leave-one-score-group selections is decision sensitivity,
not nested refitting or independent truth. One-SE heuristic is not a
confidence interval. Historical mean-minimum selector remains unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from hashlib import sha256
import json
import numpy as np
from .sparse_observed_map import SparseFitScore

POLICIES=("one_se_worst","one_se_regret","one_se_consensus")

@dataclass(frozen=True)
class SparseStabilityDecision:
    policy:str
    selected:SparseFitScore
    original:SparseFitScore
    eligible_blocks:tuple[tuple[int,...],...]
    one_se_threshold:float
    selected_worst_group_loss:float
    original_worst_group_loss:float
    selected_worst_regret:float
    original_worst_regret:float
    selected_consensus:float
    original_consensus:float
    leave_score_group_winners:tuple[tuple[int,...],...]
    fit_groups:tuple
    execution_permitted:bool=field(default=False,init=False)

    @property
    def digest(self):
        def wire(s):
            return (s.blocks,s.coordinates,s.requested_rank,s.fraction,s.loss,s.loss_se,s.group_losses)
        payload=("goa.sparse-stability.v1",self.policy,wire(self.selected),wire(self.original),self.eligible_blocks,
                 self.one_se_threshold,self.selected_worst_group_loss,self.original_worst_group_loss,
                 self.selected_worst_regret,self.original_worst_regret,self.selected_consensus,self.original_consensus,
                 self.leave_score_group_winners,self.fit_groups)
        return sha256(json.dumps(payload,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def select_stable_sparse(candidates,fit_groups,*,policy):
    if (policy not in POLICIES or type(candidates)is not tuple or not candidates
        or any(type(v)is not SparseFitScore for v in candidates)or type(fit_groups)is not tuple
        or len(fit_groups)<5 or tuple(sorted(set(fit_groups)))!=fit_groups or
        len({(len(v.blocks),len(v.coordinates),v.requested_rank)for v in candidates})!=1
        or len({v.blocks for v in candidates})!=len(candidates)):
        raise ValueError("fixed equal-budget FIT stability candidates")
    # Canonical candidate ordering, fixed tie rule.
    ordered=tuple(sorted(candidates,key=lambda v:(v.blocks,v.fraction)))
    L=np.asarray([v.group_losses for v in ordered],dtype=float)
    if L.shape!=(len(ordered),len(fit_groups))or not np.isfinite(L).all()or np.any(L<0)or not np.isfinite(L.sum(1)).all():
        raise ValueError("exact whole-group FIT loss lineage")
    for a,v in zip(L,ordered):
        if not np.isfinite(v.loss)or not np.isfinite(v.loss_se)or float(np.mean(a))!=v.loss or float(np.std(a,ddof=1)/np.sqrt(len(a)))!=v.loss_se:
            raise ValueError("FIT summary inconsistent with group losses")
    original=min(range(len(ordered)),key=lambda i:(ordered[i].loss,ordered[i].blocks,ordered[i].fraction))
    threshold=ordered[original].loss+ordered[original].loss_se
    eligible=tuple(i for i,v in enumerate(ordered)if v.loss<=threshold)
    worst=np.max(L,axis=1);regret=np.max(L-np.min(L,axis=0),axis=1)
    # Sensitivity of the subset decision to removal of an existing
    # FIT score vote. Models behind other votes may have seen that actor;
    # explicitly NOT a second nested CV or independent source count.
    votes=[]
    for j in range(len(fit_groups)):
        means=(L.sum(1)-L[:,j])/(len(fit_groups)-1)
        win=min(range(len(ordered)),key=lambda i:(means[i],ordered[i].blocks,ordered[i].fraction))
        votes.append(ordered[win].blocks)
    consensus=np.asarray([np.mean([len(set(v.blocks)&set(q))/len(set(v.blocks)|set(q))for q in votes])for v in ordered])
    def key(i):
        v=ordered[i]
        if policy=="one_se_worst":return worst[i],v.loss,v.blocks,v.fraction
        if policy=="one_se_regret":return regret[i],worst[i],v.loss,v.blocks,v.fraction
        return -consensus[i],worst[i],v.loss,v.blocks,v.fraction
    chosen=min(eligible,key=key)
    return SparseStabilityDecision(policy,ordered[chosen],ordered[original],tuple(ordered[i].blocks for i in eligible),
        float(threshold),float(worst[chosen]),float(worst[original]),float(regret[chosen]),float(regret[original]),
        float(consensus[chosen]),float(consensus[original]),tuple(votes),fit_groups)

def choose_stable_sparse(family,nblocks,rank,*,policy):
    decision=select_stable_sparse(family.candidates(nblocks,rank),tuple(map(int,sorted(set(family.groups)))),policy=policy)
    return family.build(decision.selected),decision

"""Wave48 isolated CPU B1 mesh: causal recognition on a silent prefix tick.
One native owner, common fixed graph/base, exact or capped row memory.
Only native learn changes learned weights. Switch views by copying normalized
absolute rows into the same owned tensors; never mutate source/target support.
"""
from dataclasses import dataclass, replace
import hashlib
from time import perf_counter_ns
import numpy as np
import torch

from native_plasticity_credit import NativeCreditSession
from plasticity_credit import CreditPolicy
from contextual_engrams import (FALLBACK, ContextPolicy, ContextDecision,
                                 RecurrentContexts, RowEngrams, RewardTrust,
                                 RewardPolicy)

MODES=("global","global_reliable","context_dense","context_sparse",
       "context_capped","context_reliable")


@dataclass(frozen=True)
class EngramReceipt:
    native: object
    context: ContextDecision
    feature: tuple
    store: object
    cue_key: int|None
    trust: str
    authority: float
    budget: float
    installed_l1: float
    working_sha256: str
    store_ns: int


def _dominant(spikes):
    f=spikes.reshape(-1)
    if f.numel()<2:return None
    vals,ids=torch.topk(f,2)
    if float(vals[0])<=0 or float(vals[1])>=.8*float(vals[0]):return None
    return int(ids[0])


def _flat(weights):
    k=weights[0].shape[-1]
    return np.concatenate([w.detach().numpy().reshape(-1,k) for w in weights],axis=0)


def _install(weights,rows):
    start=0
    for w in weights:
        n=w.numel()//w.shape[-1]
        w.copy_(torch.from_numpy(rows[start:start+n].reshape(tuple(w.shape))))
        start+=n
    if start!=len(rows):raise ValueError("engram row extent")


class ContextualSession:
    def __init__(self,owner,mode="context_sparse",policy=CreditPolicy(),
                 context_policy=ContextPolicy(),reward_policy=RewardPolicy(),row_cap=12):
        if mode not in MODES or type(policy) is not CreditPolicy:
            raise ValueError("context mode")
        self.native=NativeCreditSession(owner,"history_budget",policy)
        self.mode,self.policy=mode,policy
        self.contexts=RecurrentContexts(owner.n_population,context_policy)
        self.store=RowEngrams(_flat(self.native._weights),context_policy.max_contexts,
                              dense=mode=="context_dense",
                              row_cap=row_cap if mode=="context_capped" else None)
        self.trust=RewardTrust(owner.n_population,reward_policy)
        self.phase="fresh"
        self.decision=None
        self.feature=None
        self.prefix_ticks=0
        self.cue_ticks=0
        self.last_prefix_silent=False
        self.cue_key=None
        self._cue_seen=False
        self.store_ns=0

    @property
    def next_tick(self):return self.native.next_tick
    @property
    def logical_steps(self):return self.native._owner.total_steps
    @property
    def total_updates(self):return self.native._owner.total_updates

    @torch.no_grad()
    def start_episode(self):
        if self.phase not in ("fresh","rewarded"):raise ValueError("unfinished episode")
        start=perf_counter_ns()
        self.native.reset_episode()
        # Encoding view is always the identical frozen common base, including
        # shared/global controls, before context-dependent credit begins.
        _install(self.native._weights,self.store.base.copy())
        self.phase="prefix";self.prefix_ticks=0;self.cue_ticks=0
        self.last_prefix_silent=False;self.decision=None;self.feature=None
        self.cue_key=None;self._cue_seen=False
        self.store_ns+=perf_counter_ns()-start

    @torch.no_grad()
    def step(self,spikes,zone_weights,chemistry):
        if self.phase not in ("prefix","cue"):raise ValueError("episode phase")
        frame=self.native.step(spikes,zone_weights,chemistry)
        if self.phase=="prefix":
            self.prefix_ticks+=1
            self.last_prefix_silent=not bool(spikes.any())
        else:
            self.cue_ticks+=1
            if not self._cue_seen and bool(spikes.any()):
                self.cue_key=_dominant(spikes)
                self._cue_seen=True
        return frame

    def _select(self,feature,learn):
        if self.mode.startswith("global"):
            return ContextDecision(FALLBACK,"global",float(np.linalg.norm(feature.astype(np.float64))),
                                   0.,0.,0)
        return self.contexts.recognize(feature,learn=learn)

    @torch.no_grad()
    def bind_context(self):
        if self.phase!="prefix" or self.prefix_ticks<2 or not self.last_prefix_silent:
            raise ValueError("context requires an observed silent prefix boundary")
        self.native._guard()
        start=perf_counter_ns()
        # Nothing but the actual recurrent population state is seen here.
        self.feature=self.native._owner.population_state[0].numpy().copy()
        self.decision=self._select(self.feature,True)
        _install(self.native._weights,self.store.materialize(self.decision.bank))
        # Delimit teaching window, preserving actual recurrent state and
        # monotonic ticks. Frozen context encoder never gets prefix credit.
        self.native.router.reset_episode()
        for e in self.native._traces:e.zero_()
        self.phase="cue"
        self.store_ns+=perf_counter_ns()-start
        return self.decision

    @torch.no_grad()
    def reward(self,credit,sample):
        from ziwago.cortex.moe_cortex import MeshPlasticitySample
        if (self.phase!="cue" or not self.cue_ticks or type(sample) is not MeshPlasticitySample
                or sample.tick_id!=self.next_tick-1 or credit.device.type!="cpu"
                or credit.dtype!=torch.float32 or credit.shape!=(self.native._owner.n_population,)
                or not bool(torch.isfinite(credit).all()) or bool((credit.abs()>1e3).any())):
            raise ValueError("tick-aligned cue reward")
        self.native._guard()
        self.phase="settling" # failures poison the private session; discard rather than retry
        start=perf_counter_ns()
        bank=self.decision.bank
        authority,reason=1.,"disabled"
        if self.mode.endswith("reliable"):
            authority,reason=self.trust.observe(bank,self.cue_key,credit.detach().numpy())
        budget=self.policy.budget*authority
        before=_flat(self.native._weights)
        self.native.router.policy=replace(self.policy,budget=budget)
        ns=perf_counter_ns()-start
        try:
            receipt=self.native.reward(credit,sample)
        finally:
            self.native.router.policy=self.policy
        start=perf_counter_ns()
        full=_flat(self.native._weights)
        stored=self.store.commit(bank,full)
        effective=self.store.materialize(bank)
        if stored.discarded_rows:
            _install(self.native._weights,effective)
        else:
            # Exact sparse/dense reconstruction, independent of native norm.
            if not np.array_equal(effective.view(np.uint32),full.view(np.uint32)):
                raise AssertionError("exact engram reconstruction")
        sha=hashlib.sha256(effective.tobytes()).hexdigest()
        installed=float(np.abs(effective.astype(np.float64)-before).sum())
        self.native._guard()
        self.phase="rewarded"
        ns+=perf_counter_ns()-start
        self.store_ns+=ns
        return EngramReceipt(receipt,self.decision,tuple(map(float,self.feature)),
                             stored,self.cue_key,reason,authority,budget,installed,sha,ns)

    @torch.no_grad()
    def eval_owner(self):
        """Independent owner in frozen encoding view. No evaluation learning."""
        if self.phase not in ("fresh","rewarded"):raise ValueError("settled eval only")
        o=self.native.snapshot()
        o.population_state.zero_();o.eligibility.zero_();o.recurrent_eligibility.zero_()
        _install((o.zone_connection_weights,o.recurrent_connection_weights),self.store.base.copy())
        return o

    @torch.no_grad()
    def eval_bind(self,o):
        """Read-only context admission from a detached owner's native state."""
        if o is self.native._owner or self.phase not in ("fresh","rewarded"):
            raise ValueError("detached settled evaluation owner required")
        d=self._select(o.population_state[0].numpy().copy(),False)
        _install((o.zone_connection_weights,o.recurrent_connection_weights),
                 self.store.materialize(d.bank))
        o.eligibility.zero_();o.recurrent_eligibility.zero_()
        return d

    def memory_digest(self):
        return self.store.digest(),self.contexts.digest()

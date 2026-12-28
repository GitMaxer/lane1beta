"""Wave49 native staged context experiment. Reuses the Wave48 immutable
encoding view, native history credit and the one native learn contract.
Lifecycle transitions occur only at the silent prefix boundary.
"""
from dataclasses import dataclass
from time import perf_counter_ns
import torch
from native_contextual_engrams import ContextualSession,_flat
from contextual_engrams import ContextPolicy
from plasticity_credit import CreditPolicy
from self_organizing_context import (LifePolicy,SelfOrganizingContexts,
                                     HybridRowEngrams)

LIFE_MODES=("life_no_cone","life_geometry","life_hybrid","life_dense")


@dataclass(frozen=True)
class LifecycleReceipt:
    base: object
    transfers: tuple
    encoding: str
    active: tuple
    archive_bytes: int
    atom_bytes: int
    teacher_bytes: int
    lifecycle_ns: int


class LifecycleSession(ContextualSession):
    def __init__(self,owner,mode="life_hybrid",policy=CreditPolicy(),life=LifePolicy()):
        if mode not in LIFE_MODES or type(life) is not LifePolicy:
            raise ValueError("lifecycle mode")
        super().__init__(owner,"context_sparse",policy,ContextPolicy(max_contexts=life.slots))
        self.mode=mode
        self.contexts=SelfOrganizingContexts(owner.n_population,life,
                    decompose=mode!="life_no_cone",teacher=mode in ("life_hybrid","life_dense"))
        self.store=HybridRowEngrams(_flat(self.native._weights),life,
                                  force="dense" if mode=="life_dense" else None)
        self.lifecycle_ns=0
        self._transfers=()
        self._decision_ns=0

    def _select(self,feature,learn):
        if not learn:return self.contexts.recognize(feature,learn=False)
        start=perf_counter_ns()
        d=self.contexts.recognize(feature,learn=True,safe_pairs=self.store.safe_pairs(self.contexts))
        self._transfers=self.store.apply_events(d.events,self.contexts.active)
        self._decision_ns=perf_counter_ns()-start
        self.lifecycle_ns+=self._decision_ns
        return d

    @torch.no_grad()
    def reward(self,credit,sample):
        r=super().reward(credit,sample)
        start=perf_counter_ns()
        self.contexts.settle(r.context,r.cue_key,credit.detach().numpy())
        ns=perf_counter_ns()-start
        self.lifecycle_ns+=ns
        return LifecycleReceipt(r,self._transfers,self.store.encoding(r.context.bank),
            tuple(sorted(self.contexts.active.items())),self.store.archive_bytes,
            self.contexts.retained_bytes,self.contexts.ledger.signature_bytes,
            self._decision_ns+ns)

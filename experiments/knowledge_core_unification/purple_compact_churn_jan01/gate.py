"""Research-only bootstrap and planning override; sole M/issuance unchanged."""
from types import MappingProxyType
from ..hkb.body import KnowledgeBody
from ..hkb.compact_hybrid import CompactPage
from ..hkb.contract import require
from ..purple_hkb_delta_issuance_jan01.issuance import Incidence,Pending
from ..purple_hkb_delta_issuance_jan01.guard import OwnerGuard
from ..purple_hkb_delta_issuance_jan01.directory import apply,seal
from ..purple_compact_sole_jan01.carrier import CodecPolicy,CompactM,raw_cost
from ..purple_compact_sole_jan01.gate import CompactGate,CompactIssued,initial_descriptors,verify,combined_cost
from ..purple_compact_scale_jan01.gate import ScaleGate
from .planner import ChurnGeometry,ChurnPolicy,LocalLimit,materialize
class ChurnGate(ScaleGate):
    def __init__(self,owner,policy,combined_budget,plan_policy=ChurnPolicy()):
        require(type(owner)is KnowledgeBody and type(policy)is CodecPolicy and policy.representation=='compact' and policy.locality=='sticky' and all(p in owner.roles for p in policy.predicates),'typed structural owner/codec')
        require(type(combined_budget)is int and 0<combined_budget<=2**31 and type(plan_policy)is ChurnPolicy,'hard cap')
        epoch=owner._atlas.epoch;self.geometry=ChurnGeometry(policy.seed,plan_policy)
        incidence=Incidence(owner);expected,reads=initial_descriptors(owner,incidence,policy);root,n=apply(None,expected)
        memory=materialize(owner,policy,root,self.geometry)
        require(sum(raw_cost(p.slots,p.width,p.geo)for p in memory.pages)<=policy.layout_budget,'hard raw layout cap')
        pins,metrics=verify(memory,root,len(expected));cost=combined_cost(memory,incidence,root)
        require(epoch==owner._atlas.epoch and cost['combined']<=combined_budget,'bootstrap budget or concurrent source')
        self.owner=owner;self.predicates=policy.predicates;self.policy=policy;self.combined_budget=combined_budget
        self.incidence=incidence;self.guard=OwnerGuard(owner);self._source_root=root;self._serial=0;self.plan=None;self.pending=None;self._page_pins=pins
        self.issued=CompactIssued(self,memory,epoch,root,len(expected),memory.generation,memory.pages,seal(root),MappingProxyType(dict(metrics,bootstrap_nodes=n,source_fact_reads=reads,**incidence.metrics)))
        self._pending_operations=();require(self.issued.current(),'bootstrap source changed')
    def build_candidate(self,delta,*,rebuild=False):
        require(type(delta)is Pending and delta is self.pending and delta.prior is self.issued and self.guard.current()and delta.epoch==self.guard.epoch,'unqualified pending source')
        cache=self.geometry;cache.local_checks=0;cache.local_limit=None if rebuild else cache.churn.max_local_checks
        try:return materialize(self.owner,self.policy,delta.root,cache,self.issued.memory,rebuild=rebuild)
        except LocalLimit as exc:raise ValueError(str(exc)) from exc
        finally:cache.local_limit=None
    def recover_explicit(self,delta,*,expected_cap,expected_raw_cap):
        """Explicit expensive recovery only at the exact existing caps.
        No source replay, no second mutation, no implicit budget escalation.
        Same SourceChange interface as normal CompactGate.resume().
        """
        from ..purple_hkb_public_interface_jan01.interface import SourceChange
        require(type(delta)is Pending and delta is self.pending and delta.prior is self.issued and self.guard.current()and delta.epoch==self.guard.epoch,'unqualified explicit recovery')
        require(type(expected_cap)is int and expected_cap==self.combined_budget and type(expected_raw_cap)is int and expected_raw_cap==self.policy.layout_budget,'explicit recovery cap mismatch')
        try:
            candidate=self.build_candidate(delta,rebuild=True);issued=self.issue(candidate,delta,budget=expected_cap)
            result=SourceChange(issued.epoch,issued.generation,issued.source_seal,'source_and_memory_current',delta.affected,self._pending_operations)
            self._pending_operations=();return result
        except (ValueError,TypeError,OverflowError)as exc:
            return SourceChange(delta.epoch,None,delta.source_seal,'source_committed_memory_pending',delta.affected,self._pending_operations,str(exc))

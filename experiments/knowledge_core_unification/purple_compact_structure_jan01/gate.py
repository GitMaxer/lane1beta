"""Research-only bootstrap and planning override; sole M/issuance unchanged."""
from types import MappingProxyType
from ..hkb.body import KnowledgeBody
from ..hkb.contract import require
from ..purple_hkb_delta_issuance_jan01.issuance import Incidence,Pending
from ..purple_hkb_delta_issuance_jan01.guard import OwnerGuard
from ..purple_hkb_delta_issuance_jan01.directory import apply,seal
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate,CompactIssued,initial_descriptors,verify,combined_cost
from .planner import Geometry,PlanPolicy,materialize
class StructuralGate(CompactGate):
    def __init__(self,owner,policy,combined_budget,plan_policy=PlanPolicy()):
        require(type(owner)is KnowledgeBody and type(policy)is CodecPolicy and policy.representation=='compact' and policy.locality=='sticky' and all(p in owner.roles for p in policy.predicates),'typed structural owner/codec')
        require(type(combined_budget)is int and 0<combined_budget<=2**31 and type(plan_policy)is PlanPolicy,'hard cap')
        epoch=owner._atlas.epoch;self.geometry=Geometry(policy.seed,plan_policy)
        incidence=Incidence(owner);expected,reads=initial_descriptors(owner,incidence,policy);root,n=apply(None,expected)
        memory=materialize(owner,policy,root,self.geometry)
        pins,metrics=verify(memory,root,len(expected));cost=combined_cost(memory,incidence,root)
        require(epoch==owner._atlas.epoch and cost['combined']<=combined_budget,'bootstrap budget or concurrent source')
        self.owner=owner;self.predicates=policy.predicates;self.policy=policy;self.combined_budget=combined_budget
        self.incidence=incidence;self.guard=OwnerGuard(owner);self._source_root=root;self._serial=0;self.plan=None;self.pending=None;self._page_pins=pins
        self.issued=CompactIssued(self,memory,epoch,root,len(expected),memory.generation,memory.pages,seal(root),MappingProxyType(dict(metrics,bootstrap_nodes=n,source_fact_reads=reads,**incidence.metrics)))
        self._pending_operations=();require(self.issued.current(),'bootstrap source changed')
    def build_candidate(self,delta,*,rebuild=False):
        require(type(delta)is Pending and delta is self.pending and delta.prior is self.issued and self.guard.current()and delta.epoch==self.guard.epoch,'unqualified pending source')
        return materialize(self.owner,self.policy,delta.root,self.geometry,self.issued.memory,rebuild=rebuild)

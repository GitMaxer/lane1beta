"""Detached exact shared lattice gate using implicit integer geometry from bootstrap."""
from types import MappingProxyType
from ..hkb.body import KnowledgeBody
from ..hkb.contract import require
from ..purple_hkb_delta_issuance_jan01.issuance import Incidence,Pending
from ..purple_hkb_delta_issuance_jan01.guard import OwnerGuard
from ..purple_hkb_delta_issuance_jan01.directory import apply,seal
from ..purple_compact_sole_jan01.gate import initial_descriptors
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_shared_basis_jan01.gate import SharedGate,Issued,verify,cost
from .fast_capture import bootstrap,revise
from .decoder import IntegerCache
class FastIntegerGate(SharedGate):
    def __init__(self,owner,policy,combined_budget,cache_budget=2<<20,pair_budget=128<<10,work=32<<20):
        require(type(owner)is KnowledgeBody and type(policy)is Policy and policy.carrier=='geo'and policy.lattice_bits==40 and all(p in owner.roles for p in policy.predicates)and type(combined_budget)is int and combined_budget>0,'integer lattice owner/codec')
        self.owner=owner;self.policy=policy;self.predicates=policy.predicates;self.combined_budget=combined_budget;self.cache=IntegerCache(cache_budget,pair_budget,work)
        epoch=owner._atlas.epoch;inc=Incidence(owner);expected,n=initial_descriptors(owner,inc,policy);root,_=apply(None,expected)
        m,s=bootstrap(owner,policy,root,self.cache);pins,v=verify(m,root,len(expected),self.cache)
        require(cost(m,inc,root)['combined']<=combined_budget and epoch==owner._atlas.epoch,'bootstrap cap')
        self.incidence=inc;self.guard=OwnerGuard(owner);self._source_root=root;self._serial=0;self.plan=None;self.pending=None;self._page_pins=pins
        self.issued=Issued(self,m,epoch,root,len(expected),m.generation,m.pages,seal(root),MappingProxyType(s|v));require(self.issued.current(),'bootstrap changed')
    def build_candidate(self,d):
        require(type(d)is Pending and d is self.pending and d.prior is self.issued and self.guard.current()and d.epoch==self.guard.epoch,'stale pending')
        return revise(self.issued,d.root,d.affected,self.cache)

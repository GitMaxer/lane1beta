"""One common PersistentAtlas source authority + sole shared lattice M.
Actual common source CAS is reused, not duplicated or monkey-patched.
"""
from types import MappingProxyType
from ..hkb.body import KnowledgeBody
from ..hkb.contract import require,encode
from ..purple_hkb_delta_issuance_jan01.issuance import Pending
from ..purple_hkb_delta_issuance_jan01.directory import apply,seal,records
from ..purple_delta_source_20270101.persistent import nodes
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas,bootstrap as atlas_bootstrap
from ..purple_hkb_persistent_atlas_jan01.guard import PersistentGuard
from ..purple_hkb_key_audit_jan01.incidence import Incidence
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,initial_descriptors
from ..purple_shared_basis_jan01.codec import Policy,Memory,GeometryCache
from ..purple_shared_basis_jan01.gate import SharedGate,Issued,verify,bootstrap,revise
from ..purple_integer_residual_jan01.decoder import IntegerCache
from ..purple_integer_residual_jan01.fast_capture import bootstrap as fast_bootstrap,revise as fast_revise

def combined_cost(memory,incidence,root):
    # Same common persistent source wire accounting as PersistentCompactGate;
    # shared M adds exact dictionary/meta/payload framing, no raw duplicate.
    o=memory.owner;a=memory.allocation();journal=len(o.dumps());directory=len(encode(sorted(records(root).items())))+32*nodes(root)
    refs=sum(map(len,incidence.sources.values()));inc=len(encode([(e,[(p.source_id,p.revision)for p in ps])for e,ps in sorted(incidence.sources.items())]))+8*refs
    pp=8*len(memory.pages)+128
    return dict(source_journal=journal,source_directory=directory,incidence=inc,total=journal+directory+inc,m_wire=a['total'],m=a,authority_page_pins=pp,combined=journal+directory+inc+a['total']+pp,pages=len(memory.pages),slots=len(memory._index))
class PersistentSharedGate(SharedGate):
    # Unaltered common source commit uses precise scalar preimages,
    # independent immutable Atlas audit, exact Transition. It is
    # representation-independent: only current issued descriptor contract.
    commit=PersistentCompactGate.commit
    def __init__(self,owner,policy,combined_budget,cache_budget=448<<10,pair_budget=96<<10,work=32<<20):
        require(type(owner)is KnowledgeBody and type(owner._atlas)is PersistentAtlas and type(policy)is Policy and policy.lattice_bits==40 and all(p in owner.roles for p in policy.predicates)and type(combined_budget)is int and 0<combined_budget<=2**31,'typed persistent shared owner/codec')
        epoch=owner._atlas.epoch;require(atlas_bootstrap(owner).seal==owner._atlas._state.seal,'incomplete immutable Atlas bootstrap')
        self.owner=owner;self.policy=policy;self.predicates=policy.predicates;self.combined_budget=combined_budget
        self.cache=IntegerCache(cache_budget,pair_budget,work)if policy.carrier=='geo'else GeometryCache(0,work)
        inc=Incidence(owner);expected,n=initial_descriptors(owner,policy);root,_=apply(None,expected)
        fn=fast_bootstrap if policy.carrier=='geo'else bootstrap;m,s=fn(owner,policy,root,self.cache);pins,v=verify(m,root,len(expected),self.cache)
        require(combined_cost(m,inc,root)['combined']<=combined_budget and epoch==owner._atlas.epoch,'bootstrap cap')
        self.incidence=inc;self.guard=PersistentGuard(owner);self._source_root=root;self._serial=0;self.plan=None;self.pending=None;self._page_pins=pins;self.transition=None
        self.issued=Issued(self,m,epoch,root,len(expected),m.generation,m.pages,seal(root),MappingProxyType(dict(s|v,bootstrap_fact_reads=n,**inc.metrics)));require(self.issued.current(),'bootstrap changed')
    def allocation(self):
        m=self.issued.memory;a=combined_cost(m,self.incidence,self.issued.root if self.pending is None else self.pending.root)
        if self.pending is not None:
            def walk(r):
                if r is not None:yield r;yield from walk(r.left);yield from walk(r.right)
            new={id(n)for n in walk(self.pending.root)};extra=sum(32+(len(encode(n.value.records))if n.value is not None else 0)for n in walk(self.issued.root)if id(n)not in new);a['pending_prior_root_extra']=extra;a['combined']+=extra
        return a|dict(cache=self.cache.accounting())
    def build_candidate(self,d):
        require(type(d)is Pending and d is self.pending and d.prior is self.issued and self.guard.current()and d.epoch==self.guard.epoch,'stale pending')
        fn=fast_revise if self.policy.carrier=='geo'else revise
        return fn(self.issued,d.root,d.affected,self.cache)
    def issue(self,candidate,d,*,budget=None):
        require(type(d)is Pending and d is self.pending and d.prior is self.issued and self.guard.current()and d.epoch==self.guard.epoch,'forged delta')
        m,stats=candidate;require(type(m)is Memory and m.owner is self.owner and m.policy==self.policy and m.epoch==d.epoch,'foreign codec')
        require(self.issued.root is self._source_root and self.issued.source_seal==seal(self.issued.root),'altered old root')
        cap=self.combined_budget if budget is None else budget;require(type(cap)is int and cap==self.combined_budget,'immutable combined cap')
        pins,v=verify(m,d.root,d.count,self.cache,self.issued,self._page_pins);require(combined_cost(m,self.incidence,d.root)['combined']<=cap,'combined hard cap')
        require(self.guard.current()and m.current()and m.content_current(),'source changed during issue')
        new=Issued(self,m,d.epoch,d.root,d.count,m.generation,m.pages,seal(d.root),MappingProxyType(dict(d.metrics)|stats|v))
        self.issued=new;self._page_pins=pins;self._source_root=d.root;self.pending=None;require(new.current(),'issue changed');return new
    def _state(self):
        require(self.guard.current(),'owner changed outside issued interface')
        live=self.issued.current();return (self.owner._atlas.epoch,self.issued.generation if live else None,seal(self.issued.root if live else self.pending.root)if live or self.pending is not None else None)

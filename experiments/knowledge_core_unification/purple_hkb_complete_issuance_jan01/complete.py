"""Owner-bound, source-complete HKB generation issuance.

A self-consistent page hash proves byte consistency, not that no live facts were
omitted or displaced. Validate the entire source-qualified directory and every
field once against the live Atlas. Never use Atlas values as decode input.
No external cryptographic authority is asserted: source owner and process
integrity are trusted. A fresh epoch requires new issuance.
"""
from dataclasses import dataclass, field
from collections import Counter, defaultdict
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode, require
from ..hkb.body import KnowledgeBody, _id
from ..hkb.joint import factual
from ..hkb.superposition import Memory, Slot, _probe, values, TOL
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.budget_pages import BudgetMemory
from ..hkb.sealed_read import SealedMemory, _page_digest, _layout
from ..hkb.content_scalar import SearchGeometry
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Session

TYPES=(Memory,HybridMemory,BudgetMemory)


def _blocks(memory):
    return memory.pages if type(memory) is Memory else memory.blocks


def _source_inventory(owner,predicates):
    result={}
    expected_postings=defaultdict(Counter)
    for _,row in owner._active.values():
        if row.predicate in predicates:
            for k in owner._keys(row):
                expected_postings[k][_id(row.scope,row.event)]+=1
    actual={k:dict(v) for k,v in owner._postings.items() if k[3] in predicates}
    require(actual=={k:dict(v) for k,v in expected_postings.items()},'incomplete or changed source incidence index')
    for prefix in sorted(expected_postings):
        pred,role=prefix[3:5]
        if pred not in predicates:continue
        left,right=owner.roles[pred]
        require(role in (left,right),'unknown source orientation')
        key=prefix+(right if role==left else left,)
        facts=factual(owner,_probe(key))
        if facts.paired.rows:
            require(facts.evidence.status=='observed','unqualified source field')
            result[key]=(Slot.from_facts(key,facts),facts.paired)
    return result


def _same_field(a,b):
    return (tuple((i,l) for i,l,_ in a.rows)==tuple((i,l) for i,l,_ in b.rows)
            and np.max(np.abs(values(a)-values(b)),initial=0.)<=TOL)


@dataclass(frozen=True,init=False)
class CompleteSeal:
    memory: object
    owner: KnowledgeBody
    epoch:int
    generation:str
    predicates:tuple
    directory_pin:str
    count:int
    _pages:tuple=field(repr=False,compare=False)
    _owner_namespace:str=field(repr=False,compare=False)
    _issued:tuple=field(repr=False,compare=False)

    @classmethod
    def issue(cls,memory,owner):
        require(type(owner)is KnowledgeBody and type(memory) in TYPES and memory.owner is owner,'typed same owner')
        epoch=owner._atlas.epoch
        require(memory.current() and memory.content_current(),'stale or corrupt candidate')
        predicates=memory.predicates
        require(type(predicates)is tuple and 0<len(predicates)<=32 and len(set(predicates))==len(predicates)
                and all(type(p)is str and p in owner.roles for p in predicates),'typed predicate policy')
        expected=_source_inventory(owner,predicates)
        pages=_blocks(memory);seen=set()
        require(type(pages)is tuple,'immutable pages')
        for page in pages:
            decoded=page.unbind(memory.seed)
            require(type(decoded)is dict,'unrecoverable candidate page')
            require(decoded.keys()=={s.key for s in page.slots},'candidate layout disagreement')
            for slot in page.slots:
                require(slot.key not in seen and slot.key in expected,'duplicate or foreign address')
                source_slot,source_field=expected[slot.key]
                require(slot==source_slot,'missing or changed source witness')
                require(_same_field(decoded[slot.key],source_field),'candidate suppressed or replaced source field')
                seen.add(slot.key)
        require(seen==set(expected),'incomplete source inventory')
        require(owner._atlas.epoch==epoch and memory.current() and memory.content_current(),'concurrent source change')
        pin=sha256(encode([(k,hex(v[0].mask),v[0].proof) for k,v in sorted(expected.items())])).hexdigest()
        result=object.__new__(cls)
        vals=dict(memory=memory,owner=owner,epoch=epoch,generation=memory.generation,predicates=predicates,
                  directory_pin=pin,count=len(expected),_pages=pages,_owner_namespace=owner._owner.namespace)
        for key,value in vals.items():object.__setattr__(result,key,value)
        object.__setattr__(result,'_issued',(memory,owner,epoch,memory.generation,predicates,pin,len(expected),pages,owner._owner.namespace))
        return result

    def current(self):
        try:
            m=self.memory; o=self.owner
            return (type(self)is CompleteSeal and type(m) in TYPES and m.owner is o and type(o)is KnowledgeBody
                    and self._issued[0] is m and self._issued[1] is o and self._issued[7] is self._pages
                    and self._issued[2:7]==(self.epoch,self.generation,self.predicates,self.directory_pin,self.count)
                    and self._issued[8]==self._owner_namespace
                    and m.epoch==self.epoch==o._atlas.epoch and m.generation==self.generation
                    and m.predicates==self.predicates and o._owner.namespace==self._owner_namespace
                    and _blocks(m) is self._pages and m.current() and m.content_current())
        except (ValueError,TypeError,AttributeError,OverflowError):return False


class CompleteSession:
    """Use complete issuance before the existing scalar/grouped candidate reader.

    Binding to the checked seal, original pages, starts and proof layout prevents
    externally resealing a missing competitor. Results remain candidate-only;
    no write authority. Costs: issue scans each current source and unbinds page;
    current query checks complete generation and index binding, not Atlas rescan.
    """
    def __init__(self,sealed,owner):
        require(type(sealed)is SealedMemory,'stock sealed memory required')
        self.issued=CompleteSeal.issue(sealed.memory,owner)
        self.sealed=sealed;self.reader=Session(sealed,owner)
        m=sealed.memory
        starts=tuple(p.slots[0].key for p in m.pages)
        proofs=tuple((_page_digest(p),_layout(m,p)) for p in m.pages)
        require(sealed._starts==starts and sealed._proofs==proofs and sealed._pages is m.pages
                and sealed._epoch==m.epoch and sealed._generation==m.generation
                and sealed._namespace==owner._owner.namespace,'unissued lookup directory')
        self.starts=starts;self.proofs=proofs;self._geometry=None;self._geometry_pin=None
    def current(self):
        return (self.issued.current() and self.sealed.memory is self.issued.memory
                and self.sealed._pages is self.issued._pages and self.sealed._starts==self.starts
                and self.sealed._proofs==self.proofs and self.reader.seal is self.sealed
                and self.reader.owner is self.issued.owner
                and (self._geometry is None or (self._geometry.seal is self.sealed
                    and self._geometry_pin==(self._geometry._layouts,self._geometry._bounds))))
    def query(self,routes,*,mode='shared',**kwargs):
        require(mode in ('shared','adaptive','scalar') and 'reference_geometry' not in kwargs and 'adaptive' not in kwargs,
                'no unissued external search geometry')
        require(self.current(),'stale or unissued complete source')
        if mode!='shared':
            if self._geometry is None:
                self._geometry=SearchGeometry(self.sealed)
                self._geometry_pin=(self._geometry._layouts,self._geometry._bounds)
            result=self.reader.query(routes,reference_geometry=self._geometry,adaptive=mode=='adaptive',**kwargs)
        else:result=self.reader.query(routes,**kwargs)
        require(self.current(),'stale or changed complete source')
        return result

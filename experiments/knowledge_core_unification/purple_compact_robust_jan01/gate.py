"""Research-only exact/explicit semantic single-page M repair admission.
Source is validation only, never input to reconstruction. No shared gate types changed.
"""
from dataclasses import dataclass
from types import MappingProxyType
from ..hkb.contract import require,encode
from ..hkb.compact_hybrid import CompactPage
from ..hkb.superposition import Slot,_probe
from ..hkb.joint import factual
from ..hkb.compact_batch import factor_decode
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.directory import records,descriptor,lookup,seal
from ..purple_compact_sole_jan01.carrier import CompactM,page_valid,header,digest as m_digest
from ..purple_compact_sole_jan01.gate import CompactGate,CompactIssued,combined_cost
from . import parity,structured

@dataclass(frozen=True)
class RepairTicket:
    gate:object
    issued:object
    epoch:int
    source_root:object
    source_seal:str
    generation:str
    page_index:int
    desc:parity.PageDescriptor
    method:str
    header:object
    redundancy:bytes
    block_hashes:bytes
    extra:int
    cap:int

class RepairGate(CompactGate):
    def __init__(self,*args,**kw):self._repair_ticket=None;self._ticket_pin=None;super().__init__(*args,**kw)
    def allocation(self):
        a=super().allocation();extra=self._repair_ticket.extra if self._repair_ticket is not None else 0
        return a|dict(repair_redundancy=extra,combined=a['combined']+extra)
    def commit(self,plan):
        d=super().commit(plan);self._repair_ticket=None;self._ticket_pin=None;return d
    def enroll_repair(self,page_index,*,method='outer_striped',extra_cap=512):
        require(self.issued.current()and self.pending is None and type(page_index)is int and 0<=page_index<len(self.issued.pages)and method in ('outer_striped','outer_contiguous','structured'),'qualified repair enrollment')
        i=self.issued;p=i.pages[page_index];d=parity.PageDescriptor.from_page(p)
        if method=='structured':h,r,b=structured.enroll(d,p.payload,extra_cap)
        else:h,r=parity.enroll((d,),p.payload,extra_cap,1 if method=='outer_striped'else 0);b=b''
        # Redundancy wire includes existing sidecar header+seal and payload;
        # extra fixed ticket record binds epoch/root/generation/page index.
        ticket_bytes=len(encode(['hkb.sole-repair-ticket.v1',i.epoch,i.source_seal,i.generation,page_index,d.seal,method]))+32;extra=h.extra_bytes()+ticket_bytes
        require(combined_cost(i.memory,self.incidence,i.root)['combined']+extra<=self.combined_budget,'repair redundancy hard combined cap')
        t=RepairTicket(self,i,i.epoch,i.root,i.source_seal,i.generation,page_index,d,method,h,r,b,extra,self.combined_budget);self._repair_ticket=t;self._ticket_pin=self._pin(t);return t
    @staticmethod
    def _pin(t):return parity.digest(encode([t.epoch,t.source_seal,t.generation,t.page_index,t.desc.wire(),t.method,t.header.seal,t.extra,t.cap]))
    def _qualified(self,t):
        i=self.issued
        if not(type(t)is RepairTicket and t is self._repair_ticket and t.gate is self and t.issued is i and self.pending is None and self.guard.current()and t.epoch==i.epoch==self.guard.epoch and t.source_root is i.root is self._source_root and t.source_seal==i.source_seal==seal(i.root)and t.generation==i.generation==i.memory.generation and i.pages is i.memory.pages and t.cap==self.combined_budget and self._ticket_pin==self._pin(t) and i.memory.owner is self.owner and i.memory.policy==self.policy and i.memory.epoch==t.epoch and m_digest(header(self.owner,self.policy,i.pages))==t.generation and 0<=t.page_index<len(i.pages)):return False
        p=i.pages[t.page_index];d=t.desc
        if not(type(p)is CompactPage and p.owner is d.owner is self.owner and p.slots==d.slots and p.width==d.width and p.seed==d.seed and p.geo==d.geo and p.mode==d.mode and len(p.payload)==d.length and p.seal==p._validated==d.seal):return False
        if len(self._page_pins)!=len(i.pages)or any(id(q)not in self._page_pins or self._page_pins[id(q)]!=(q,q.seal)for q in i.pages):return False
        if any(not page_valid(q,self.owner,self.policy)for j,q in enumerate(i.pages)if j!=t.page_index):return False
        index={s.key:j for j,q in enumerate(i.pages)for s in q.slots};inventory={s.key:descriptor(s)for q in i.pages for s in q.slots}
        return len(index)==sum(len(q.slots)for q in i.pages)==i.count and index==dict(i.memory._index)and inventory==records(i.root)
    def repair_page(self,t,missing,*,parity_symbols=None,block_hashes=None,allow_semantic=False):
        """Repair from actual damaged payload and redundancy, source validates afterward.
        Exact mode requires original seal. Semantic installation must be explicit;
        only structured authenticated-survivor proposals qualify, not noise guesses.
        """
        try:
            if not self._qualified(t):return dict(status='stale_or_invalid_ticket')
            if type(allow_semantic)is not bool:return dict(status='invalid_request')
            old=self.issued;damaged=old.pages[t.page_index].payload
            symbols=parity_symbols
            if t.method=='structured':
                if symbols is None:symbols=parity.unpack9(t.redundancy,t.header.anchor_r)
                block_hashes=t.block_hashes if block_hashes is None else block_hashes
                status,payload=structured.repair(t.desc,t.header,damaged,missing,symbols,block_hashes)
            else:
                if symbols is None:symbols=parity.unpack9(t.redundancy,sum(t.header.counts))
                status,payload=parity.repair((t.desc,),t.header,damaged,missing,symbols)
            if payload is None:return dict(status=status)
            exact=status=='exact_repaired'
            if not exact and (t.method!='structured'or status!='semantic_proposal'or not allow_semantic):return dict(status='semantic_candidate_only')
            p=t.desc.page(payload,exact=exact);require(page_valid(p,self.owner,self.policy),'repaired page envelope')
            # Important: no recovered candidate constructed from factual data.
            # Source is first consulted here, only to validate complete proposal.
            out=factor_decode(p,None);require(type(out)is dict and set(out)=={s.key for s in p.slots},'repair decode incomplete')
            for s in p.slots:
                f=factual(self.owner,_probe(s.key))
                require(f.evidence.status=='observed'and f.paired.rows and Slot.from_facts(s.key,f)==s and descriptor(s)==lookup(old.root,s.key)and _same_field(out[s.key],f.paired),'repair source mismatch')
            pages=list(old.pages);pages[t.page_index]=p;pages=tuple(pages);m=CompactM.assemble(self.owner,self.policy,t.epoch,pages,old.memory._layout_cache,dict(repair=True,source_checks=len(p.slots),reused=len(pages)-1))
            require(len(m._index)==old.count and (m.generation==old.generation if exact else m.generation!=old.generation),'repair generation mismatch')
            require(combined_cost(m,self.incidence,old.root)['combined']+t.extra<=self.combined_budget,'repair combined cap')
            require(self._qualified(t),'repair source or untouched pages changed')
            pins={id(x):(x,x.seal)for x in pages};new=CompactIssued(self,m,t.epoch,old.root,old.count,m.generation,pages,old.source_seal,MappingProxyType(dict(repair=True,verification_fact_reads=len(p.slots),reused_pages=len(pages)-1,changed_pages=1)))
            # Atomic publication of one replacement; exact repair keeps generation,
            # but old issuance identity is retired. Drop ticket, require reenroll.
            old_pins=self._page_pins;old_ticket_pin=self._ticket_pin;self._page_pins=pins;self.issued=new;self._repair_ticket=None;self._ticket_pin=None
            if not new.current():self.issued=old;self._page_pins=old_pins;self._repair_ticket=t;self._ticket_pin=old_ticket_pin;return dict(status='repair_publication_refused')
            return dict(status='exact_repaired'if exact else'semantic_reissued',generation=new.generation,old_generation=old.generation,epoch=new.epoch,root=new.source_seal,verified=len(p.slots),reused=len(pages)-1,combined=self.allocation()['combined'],ticket_released=True)
        except (ValueError,TypeError,AttributeError,OverflowError,IndexError):return dict(status='repair_refused')

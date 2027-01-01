"""Explicit source-neutral partial migration from existing decoded M only.
Source ledger validates candidate fields; never used to construct new geometry.
"""
from dataclasses import dataclass,replace
from types import MappingProxyType
import numpy as np
from ..hkb.contract import require
from ..hkb.body import KnowledgeBody
from ..hkb.compact_hybrid import CompactPage,MODES,_coordinate,_pack,_scale,_count,_wire,decode
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..hkb.budget_pages import _bucket
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.directory import seal,records,apply
from ..purple_hkb_delta_issuance_jan01.issuance import Incidence
from ..purple_hkb_delta_issuance_jan01.guard import OwnerGuard
from ..purple_compact_sole_jan01.carrier import CompactM,CodecPolicy,raw_cost,digest,materialize as context_materialize
from ..purple_compact_sole_jan01.gate import CompactIssued,verify,combined_cost,initial_descriptors
from ..purple_compact_scale_jan01.gate import ScaleGate
from ..purple_compact_scale_jan01.planner import ScaleGeometry,ScalePolicy
from ..purple_compact_walsh_jan01.walsh import WalshCache
from ..purple_compact_walsh_jan01.session import WalshSession
from hashlib import sha256

@dataclass(frozen=True)
class MigrationPlan:
    issued:object
    epoch:int
    root:str
    generation:str
    indices:tuple
    partitions:tuple # (slots,width,geo)
    predicted_before:float
    predicted_after:float
    predicted_benefit:float
    estimated_work:float
    raw_cap:int
    combined_cap:int

def capture_decoded(owner,slots,width,seed,geo,fields):
    """No factual query or raw source in encoder: old M fields only."""
    ordinals,x=_coordinate(slots,width,seed,geo,fields);prefix=np.packbits(((ordinals[:,None]>>np.arange(6))&1).astype(np.uint8).ravel(),bitorder='little').tobytes();scale=_scale(width,_count(slots),geo);options=[]
    for mode in MODES:
        raw=_pack(x,mode,scale)
        if raw is not None:options.append((prefix+raw,mode))
    for payload,mode in sorted(options,key=lambda a:(len(a[0]),a[1])):
        decoded=decode(slots,width,seed,geo,mode,payload)
        if type(decoded)is dict and set(decoded)=={s.key for s in slots}and all(_same_field(decoded[s.key],fields[s.key])for s in slots):
            seal_=sha256(_wire(owner,slots,width,seed,geo,mode,payload)).hexdigest();p=CompactPage(owner,slots,width,seed,geo,mode,payload,seal_);object.__setattr__(p,'_validated',seal_);return p
    return None

class PlacementGate(ScaleGate):
    def __init__(self,owner,policy,combined_budget,*,context_start=False):
        if not context_start:super().__init__(owner,policy,combined_budget);return
        require(type(owner)is KnowledgeBody and type(policy)is CodecPolicy and policy.representation=='compact'and policy.locality=='sticky'and type(combined_budget)is int and 0<combined_budget<=2**31,'typed context-start placement')
        epoch=owner._atlas.epoch;inc=Incidence(owner);expected,reads=initial_descriptors(owner,inc,policy);root,n=apply(None,expected)
        context=context_materialize(owner,replace(policy,locality='context'),root);memory=CompactM.assemble(owner,policy,epoch,context.pages,None,dict(context.stats))
        pins,metrics=verify(memory,root,len(expected));require(epoch==owner._atlas.epoch and combined_cost(memory,inc,root)['combined']<=combined_budget,'context-start budget')
        self.geometry=ScaleGeometry(policy.seed,ScalePolicy());self.owner=owner;self.predicates=policy.predicates;self.policy=policy;self.combined_budget=combined_budget;self.incidence=inc;self.guard=OwnerGuard(owner);self._source_root=root;self._serial=0;self.plan=None;self.pending=None;self._page_pins=pins;self._pending_operations=()
        self.issued=CompactIssued(self,memory,epoch,root,len(expected),memory.generation,memory.pages,seal(root),MappingProxyType(dict(metrics,bootstrap_nodes=n,source_fact_reads=reads,**inc.metrics)));require(self.issued.current(),'context-start source changed')
    def migrate(self,plan):
        """No source mutation, no Pending source replay. Explicit atomic re-layout.
        All old unaffected pages retain object identity; generation changes,
        source epoch and exact directory root do not. Expired plan refuses.
        """
        old=self.issued
        require(type(plan)is MigrationPlan and plan.issued is old and old.current()and self.pending is None and self.plan is None and plan.epoch==old.epoch and plan.root==old.source_seal and plan.generation==old.generation and type(plan.raw_cap)is int and plan.raw_cap==self.policy.layout_budget and type(plan.combined_cap)is int and plan.combined_cap==self.combined_budget,'stale migration plan or caps')
        require(type(plan.indices)is tuple and 2==len(plan.indices)==len(set(plan.indices)) and all(type(i)is int and 0<=i<len(old.pages)for i in plan.indices)and type(plan.partitions)is tuple and len(plan.partitions)==2,'bounded two-page migration')
        selected=tuple(old.pages[i]for i in plan.indices);slots=tuple(s for p in selected for s in p.slots);target=tuple(s for ss,_,_ in plan.partitions for s in ss)
        require(len(slots)<=48 and len(set(slots))==len(slots)and set(target)==set(slots)and len(target)==len(slots)and len({_bucket(s)for s in slots})==1,'complete same-domain migration')
        require(all(type(ss)is tuple and ss and width in (256,512)and geo in ('hybrid','bound')for ss,width,geo in plan.partitions),'typed partition')
        require(sorted((p.width,p.geo)for p in selected)==sorted((w,g)for _,w,g in plan.partitions),'fixed geometry footprint')
        # Decode existing numeric M without consulting factual contents.
        fields={}
        for p in selected:
            x=decode(p.slots,p.width,p.seed,p.geo,p.mode,p.payload);require(type(x)is dict and set(x)=={s.key for s in p.slots},'old numeric M undecodable');fields.update(x)
        pages=[p for i,p in enumerate(old.pages)if i not in plan.indices];created=[]
        for ss,width,geo in plan.partitions:
            p=capture_decoded(self.owner,ss,width,self.policy.seed,geo,fields);require(p is not None,'source-free migration codec refused');created.append(p)
        pages=tuple(sorted(pages+created,key=lambda p:min(s.key for s in p.slots)));m=CompactM.assemble(self.owner,self.policy,old.epoch,pages,None,dict(migration=True,source_checks=0,planned=2,reused=len(pages)-2,descriptors=old.count))
        require(sum(raw_cost(p.slots,p.width,p.geo)for p in pages)<=self.policy.layout_budget,'migration raw cap')
        require(combined_cost(m,self.incidence,old.root)['combined']<=self.combined_budget,'migration combined cap')
        if m.generation==old.generation:return dict(status='no_change',generation=old.generation,epoch=old.epoch,root=old.source_seal)
        # Existing complete source verification checks actual live fields and
        # old sealed page pins; factual source never supplies the encoder.
        pins,metrics=verify(m,old.root,old.count,old,self._page_pins)
        require(old.current()and self.issued is old and self.pending is None and seal(old.root)==old.source_seal and self.guard.current(),'source changed during migration')
        new=CompactIssued(self,m,old.epoch,old.root,old.count,m.generation,pages,old.source_seal,MappingProxyType(metrics));prev=self._page_pins;self._page_pins=pins;self.issued=new
        if not new.current():self.issued=old;self._page_pins=prev;raise ValueError('migration publication refused')
        return dict(status='migrated',generation=new.generation,old_generation=old.generation,epoch=new.epoch,root=new.source_seal,verified=metrics['verification_fact_reads'],reused=metrics['reused_pages'],changed=metrics['changed_pages'],combined=self.allocation()['combined'])

class PlacementSession(WalshSession):
    def __init__(self,issued,cache):
        require(type(issued)is CompactIssued and type(issued.gate)is PlacementGate and issued.current()and type(cache)is WalshCache,'qualified placement read');self.issued=issued;self.cache=cache

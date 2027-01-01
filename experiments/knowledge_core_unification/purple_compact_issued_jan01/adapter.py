"""Compact geometry strictly subordinate to the common authoritative Gate.
No new witness issuance, no modification of TYPES or BodyInterface.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from types import MappingProxyType
from collections import defaultdict
from time import perf_counter
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.superposition import Slot,_probe
from ..hkb.joint import factual
from ..hkb.compact_hybrid import CompactPage,_wire
from ..hkb.compact_batch import CompactGeneration,FactorCache,factor_decode
from ..hkb.content_search import distance
from ..hkb.affine_capacity import _valid_key
from ..purple_hkb_complete_issuance_jan01.complete import _same_field,_blocks
from ..purple_hkb_delta_issuance_jan01.directory import records,descriptor,apply,seal,lookup
from ..purple_hkb_delta_issuance_jan01.issuance import Pending,Write,Revoke
from ..purple_delta_source_20270101.persistent import nodes
from ..purple_hkb_public_interface_jan01.interface import BodyInterface
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route

def digest(value):return sha256(encode(value)).hexdigest()

def page_intact(p,owner):
    try:return (type(p)is CompactPage and p.owner is owner and p._validated==p.seal==sha256(_wire(p.owner,p.slots,p.width,p.seed,p.geo,p.mode,p.payload)).hexdigest())
    except (ValueError,TypeError,AttributeError):return False

class _GateBridge:
    """Geometry-building cursor only. Neither writes nor issues source state.

    Pending can be materialized privately; a draft is never exposed as a live
    compact reader. Source authority stays with the original common Gate.
    """
    def __init__(self,gate):self.gate=gate;self.body=gate.owner
    @property
    def tip(self):return self.gate.guard.epoch,self.gate.guard.journal_len
    def intact(self):
        g=self.gate
        return g.guard.current() and (g.issued.current() if g.pending is None else g.pending.prior is g.issued and g.pending.epoch==self.tip[0])
    def affected(self,start):
        g=self.gate;p=g.pending
        require(self.intact() and type(p)is Pending and p is g.pending and start==(p.prior.epoch,self.tip[1]-p.metrics['writes']),'unqualified pending cursor')
        return {k[:4] for k in p.affected}

def common_wire(gate,memory,root):
    """Modeled complete retained wire, including raw authoritative geometry.

    Gate's source-root tree node digest bytes + exact leaf descriptors and
    incidence metadata; source history/journal common to every arm.
    Python object/RSS not implied by this representation model.
    """
    a=memory.allocation()
    raw=sum(a[k] for k in ('payload','directory','generation_and_epoch'))
    source=len(gate.owner.dumps())
    directory_bytes=len(encode(sorted(records(root).items())))+32*nodes(root)
    inc=gate.incidence
    incidence_bytes=len(encode([[(k,sorted(v.items()))for k,v in sorted(inc.postings.items())],
                                [(e,sorted(v.items()))for e,v in sorted(inc.events.items())],
                                [(e,sorted(v))for e,v in sorted(inc.sources.items())]]))
    raw_page_pins=64*len(_blocks(memory))+128
    return dict(authority_raw=raw,authority_page_pins=raw_page_pins,source_journal=source,source_directory=directory_bytes,incidence=incidence_bytes,total=raw+raw_page_pins+source+directory_bytes+incidence_bytes)

@dataclass(frozen=True)
class Draft:
    mode:str
    pages:tuple
    generation:object
    index:object
    wire_bytes:int
    stats:object
    _validated:str=field(default='',init=False,repr=False,compare=False)

def _stage_pin(draft,root,tip):return digest([draft.mode,tip,seal(root),draft.wire_bytes,[(p.seal,p.seed,p.width)for p in draft.pages],sorted(draft.index.items())])

def _outer_cost(mode,tip,raw_generation,source_seal):
    return len(encode(['hkb.compact-view.v1',mode,tip[0],raw_generation,source_seal,'0'*64]))

def validate_pages(pages,root,owner,prior=None):
    """Prove derivative directory equals Gate's current root.

    Full bootstrap reconstructs the root from the complete candidate. Trusted
    prior permits a transient path-copy update of the already-authoritative
    root, not a second retained authority. Page digests and complete candidate
    index are still inspected; only new source fields require exact decode.
    """
    require(type(pages)is tuple and all(page_intact(p,owner) for p in pages),'changed compact page')
    actual={};index={};verified=0;reused=0;adds={};removed={};n=0
    known={} if prior is None else {id(p):(p,p.seal)for p in prior.pages}
    if prior is not None:
        require(prior.intact() and all(page_intact(p,owner)for p in prior.pages),'unqualified prior compact root or page pin')
        retained={id(p)for p in pages}
        for pid,(p,proof)in known.items():
            if pid not in retained:
                for slot in p.slots:removed[slot.key]=None
        remaining,n=apply(prior.issuer.root,removed)
    else:remaining=None
    for i,p in enumerate(pages):
        for slot in p.slots:
            require(type(slot)is Slot and slot.key not in actual,'duplicate compact slot')
            actual[slot.key]=descriptor(slot);index[slot.key]=i
        if id(p) in known:
            require(known[id(p)]==(p,p.seal),'reused page changed');reused+=1;continue
        recovered=factor_decode(p,None)
        require(type(recovered)is dict and recovered.keys()=={s.key for s in p.slots},'changed compact geometry')
        for s in p.slots:
            require(s.key not in adds and lookup(remaining,s.key) is None and lookup(root,s.key)==descriptor(s),'foreign, displaced or stale compact slot')
            f=factual(owner,_probe(s.key));verified+=1
            require(f.evidence.status=='observed' and f.paired.rows and Slot.from_facts(s.key,f)==s and _same_field(recovered[s.key],f.paired),'suppressed compact source field')
            adds[s.key]=descriptor(s)
    if prior is None:
        expected=records(root);require(actual==expected,'incomplete compact source inventory')
    rebuilt,nn=apply(remaining,adds)
    require(seal(rebuilt)==seal(root),'incomplete compact source inventory or root integrity')
    return MappingProxyType(index),dict(verified=verified,reused=reused,root_nodes=n+nn,slots=len(actual),added_slots=len(adds),removed_slots=len(removed),delta_root=prior is not None)

def _flat_wire(owner,seed,tip,pages):
    wire=encode(['hkb.issued-direct-flat.v1',owner._owner.namespace,seed,tip,[(s.key,hex(s.mask),s.proof,p.mode,sha256(p.payload).hexdigest(),p.seal)for p in pages for s in p.slots]])
    return len(wire)+64+sum(len(p.payload)for p in pages)

def make_draft(bridge,mode,root,seed,raw_budget,budget,prior=None):
    require(bridge.intact() and mode in ('full','full_context','sticky','flat'),'unqualified geometry cursor')
    owner=bridge.body;tip=bridge.tip;expected=records(root)
    if mode=='flat':
        prev={} if prior is None else {p.slots[0].key:p for p in prior.pages};pages=[];checks=0
        for k,d in sorted(expected.items()):
            old=prev.get(k)
            if old and descriptor(old.slots[0])==d:
                require(page_intact(old,owner),'altered old compact page');pages.append(old);continue
            s=Slot(k,int(d[0],16),d[1]);p=CompactPage.capture(owner,(s,),256,seed,'flat');checks+=1
            require(p is not None,'flat codec admission');pages.append(p)
        pages=tuple(pages);cost=_flat_wire(owner,seed,tip,pages);memory=None;stats=dict(source_checks=checks,scanned=len(expected),planned=checks)
    else:
        old=prior._draft.generation if mode=='sticky' and prior else None
        memory=CompactGeneration._build(bridge,bridge.gate.predicates,seed,raw_budget,budget,'compact','sticky' if mode=='sticky' else 'context' if mode=='full_context' else 'bucket',old)
        require(memory.intact(full=True),'altered geometry draft');pages=memory.pages;cost=memory.allocation()['total'];stats=dict(memory._stats)
    require(cost<=budget,'compact derivative budget')
    index,verified=validate_pages(pages,root,owner,prior if mode not in ('full','full_context') else None)
    if memory is not None:require(dict(index)==dict(memory._index),'unqualified compact lookup index')
    require(bridge.intact() and tip==bridge.tip,'changed authoritative source during draft')
    out=Draft(mode,pages,memory,index,cost,MappingProxyType(stats|verified))
    object.__setattr__(out,'_validated',_stage_pin(out,root,tip));return out

@dataclass(frozen=True)
class CompactView:
    coordinator:object=field(repr=False,compare=False)
    issuer:object
    mode:str
    epoch:int
    generation:str
    source_seal:str
    geometry_seal:str
    _draft:Draft=field(repr=False,compare=False)
    _pin:tuple=field(repr=False,compare=False)
    common:object=field(repr=False,compare=False)
    @property
    def pages(self):return self._draft.pages
    @property
    def owner(self):return self.issuer.gate.owner
    @classmethod
    def _publish(cls,coordinator,issuer,draft,common):
        require(issuer.current(),'authoritative issuance absent')
        require(type(draft)is Draft and draft.stats['slots']==issuer.count and draft._validated==_stage_pin(draft,issuer.root,coordinator.bridge.tip),'unqualified derivative stage')
        # Recheck exact descriptor root and physical payload before exposing a
        # view. Prior validate_pages already checked every new source field.
        actual={}
        for p in draft.pages:
            require(page_intact(p,issuer.gate.owner),'altered staged page')
            for s in p.slots:
                require(s.key not in actual,'duplicate staged slot');actual[s.key]=descriptor(s)
        require(actual==records(issuer.root),'incomplete staged directory')
        require(dict(draft.index)=={s.key:i for i,p in enumerate(draft.pages)for s in p.slots},'changed staged index')
        source=seal(issuer.root)
        geom=digest([draft.mode,issuer.epoch,issuer.generation,source,[(p.seal,p.seed,p.width)for p in draft.pages]])
        pin=(issuer,draft,issuer.epoch,issuer.generation,source,geom)
        return cls(coordinator,issuer,draft.mode,issuer.epoch,issuer.generation,source,geom,draft,pin,MappingProxyType(dict(common)))
    def intact(self):
        try:return (self.coordinator.views.get(self.mode) is self and self._pin[0] is self.issuer and self._pin[1] is self._draft
                    and self._pin[2:]==(self.epoch,self.generation,self.source_seal,self.geometry_seal)
                    and self.epoch==self.issuer.epoch and self.generation==self.issuer.generation and self.source_seal==seal(self.issuer.root)
                    and self.geometry_seal==digest([self.mode,self.epoch,self.generation,self.source_seal,[(p.seal,p.seed,p.width)for p in self.pages]]))
        except (ValueError,TypeError,AttributeError):return False
    def current(self):return self.intact() and self.issuer.current()
    def allocation(self):
        outer=_outer_cost(self.mode,(self.epoch,0),self.generation,self.source_seal)
        return dict(self.common,compact_derivative=self._draft.wire_bytes,view_header=outer,combined=self.common['total']+self._draft.wire_bytes+outer,view_pages=len(self.pages))
    def read_batch(self,keys,cache=None):
        require(type(keys)is tuple and 0<len(keys)<=256 and (cache is None or type(cache)is FactorCache),'bounded compact batch/cache')
        if not self.current():return tuple(('stale_or_pending',None)for _ in keys)
        groups=defaultdict(list);out=[('missing',None)for _ in keys]
        for i,k in enumerate(keys):
            if _valid_key(k):
                page=self._draft.index.get(k)
                if page is not None:groups[page].append((i,k))
        for pid,uses in groups.items():
            p=self.pages[pid]
            decoded=factor_decode(p,cache) if page_intact(p,self.owner) else None
            if decoded is None:
                for i,k in uses:out[i]=('interference',None)
                continue
            slots={s.key:s for s in p.slots};checked={}
            for i,k in uses:
                if k not in checked:
                    f=factual(self.owner,_probe(k));slot=slots.get(k)
                    ok=slot is not None and f.evidence.status=='observed' and f.paired.rows and descriptor(slot)==lookup(self.issuer.root,k) and Slot.from_facts(k,f)==slot and k in decoded and _same_field(decoded[k],f.paired)
                    checked[k]=('recovered',decoded[k])if ok else ('interference',None)
                out[i]=checked[k]
        return tuple(out) if self.current() else tuple(('stale_or_pending',None)for _ in keys)
    def candidate_rows(self,route,cache=None,min_coverage=.5,level_weight=.5):
        """All eligible competitors, no final selection or source authority.
        Semantic ranking/uncertainty compare with common ProposalFrame.
        """
        require(type(route)is Route and self.current() and all(type(x)in (float,int)and 0<=x<=1 for x in (min_coverage,level_weight)),'unissued or invalid compact proposal')
        prefix=(*route.location,route.predicate,route.from_role)
        candidates=[]
        for p in self.pages:
            for s in p.slots:
                if s.key[:5]==prefix and s.key[6]==route.to_role and (s.mask&route.cue.mask) and (s.mask&route.cue.mask).bit_count()/len(route.cue.rows)>=min_coverage:candidates.append(s.key)
        rows=[]
        for start in range(0,len(candidates),256):
            keys=tuple(candidates[start:start+256]);results=self.read_batch(keys,cache)
            for key,(status,f)in zip(keys,results,strict=True):
                require(status=='recovered','unqualified compact competitor')
                d,c,n=distance(route.cue,f,level_weight)
                if d is not None:
                    proof=factual(self.owner,_probe(key)).evidence.pins
                    rows.append(dict(address=key,distance=d,coverage=c,support=n,pins=proof,proof=lookup(self.issuer.root,key)[1]))
        require(self.current(),'changed compact proposal generation')
        return tuple(sorted(rows,key=lambda h:(h['distance'],-h['coverage'],h['address'])))

class Coordinator:
    """Geometry publication staged alongside the existing Gate transaction.

    A valid source commit can survive a failed derived-memory budget; the
    common Gate remains pending until explicitly resumed. No source rollback
    for a valid committed mutation. Rejected source operations use Gate's
    existing rollback and leave old current views intact.
    """
    def __init__(self,interface,seed,raw_budget,total_budget,modes=('sticky','full','flat')):
        require(type(interface)is BodyInterface and interface.gate.issued.current(),'common current interface')
        require(type(seed)is int and 0<=seed<2**32 and all(type(x)is int and 0<x<=2**31 for x in (raw_budget,total_budget)),'bounded combined budgets/seed')
        require(type(modes)is tuple and bool(modes) and len(set(modes))==len(modes) and all(m in ('sticky','full','full_context','flat')for m in modes),'explicit derivative modes')
        self.interface=interface;self.gate=interface.gate;self.bridge=_GateBridge(self.gate);self.seed=seed;self.raw_budget=raw_budget
        self.total_budget=total_budget;self.modes=tuple(modes);self.views={};self.last_metrics={}
        issued=self.gate.issued;t=perf_counter();common=common_wire(self.gate,issued.memory,issued.root);self.last_metrics['common_wire_ms']=(perf_counter()-t)*1e3;self.last_metrics['drafts']={}
        for mode in self.modes:
            outer=_outer_cost(mode,self.bridge.tip,issued.generation,seal(issued.root))
            t=perf_counter();d=make_draft(self.bridge,mode,issued.root,seed,raw_budget,total_budget-common['total']-outer);draft_ms=(perf_counter()-t)*1e3
            t=perf_counter();self.views[mode]=CompactView._publish(self,issued,d,common);self.last_metrics['drafts'][mode]=dict(build_ms=draft_ms,publish_ms=(perf_counter()-t)*1e3,stats=dict(d.stats))
    def write(self,ops):
        require(self.gate.issued.current(),'source already pending')
        t=perf_counter();p=self.gate.prepare(self.gate.issued,ops)
        self.gate.commit(p);self.source_commit_ms=(perf_counter()-t)*1e3
    def resume(self,total_budget=None,*,draft_transform=None):
        g=self.gate;p=g.pending
        require(type(p)is Pending and self.bridge.intact(),'no current pending source')
        require(all(v.issuer is p.prior and v.intact()for v in self.views.values()),'foreign or altered prior compact view')
        cap=self.total_budget if total_budget is None else total_budget
        require(type(cap)is int and 0<cap<=2**31,'bounded combined budget')
        metrics=dict(source_commit_ms=self.source_commit_ms,drafts={})
        t=perf_counter();raw=g.issued.memory.refresh();metrics['raw_refresh_ms']=(perf_counter()-t)*1e3
        t=perf_counter();common=common_wire(g,raw,p.root);metrics['common_wire_ms']=(perf_counter()-t)*1e3;drafts={}
        # No writes to Gate or current views until every derivative qualifies.
        for mode in self.modes:
            prior=self.views[mode];require(prior.issuer is p.prior and prior.intact(),'foreign or altered prior compact view')
            outer=_outer_cost(mode,self.bridge.tip,raw.generation,p.source_seal)
            t=perf_counter();d=make_draft(self.bridge,mode,p.root,self.seed,self.raw_budget,cap-common['total']-outer,prior);metrics['drafts'][mode]=dict(build_ms=(perf_counter()-t)*1e3,stats=dict(d.stats))
            if draft_transform is not None:d=draft_transform(mode,d)
            # Strictly revalidate externally transformed adversarial drafts;
            # ordinary internal draft was validated by make_draft.
            if draft_transform is not None:
                index,stats=validate_pages(d.pages,p.root,g.owner,None)
                require(dict(index)==dict(d.index) and d._validated==_stage_pin(d,p.root,self.bridge.tip),'unqualified transformed directory')
            drafts[mode]=d
        require(all(d.wire_bytes+common['total']+_outer_cost(mode,self.bridge.tip,raw.generation,p.source_seal)<=cap for mode,d in drafts.items()),'combined hard budget exceeded')
        t=perf_counter();issued=g.issue(raw,p);metrics['gate_issue_ms']=(perf_counter()-t)*1e3;views={}
        for mode,d in drafts.items():
            t=perf_counter();views[mode]=CompactView._publish(self,issued,d,common);metrics['drafts'][mode]['publish_ms']=(perf_counter()-t)*1e3
        self.views=views;self.total_budget=cap;self.last_metrics=metrics
        return views

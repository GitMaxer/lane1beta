"""Bounded source-derived metadata cache, no numeric M/cache authority.
Exact guarded transaction wrapper independently derives actual source closure;
missed source actions trigger full cold rebuild. Never retain old Atlas state
beyond the explicit transaction stack. History only adds tombstones from actual
journal writes (never drops on revoke); feature scope pins separate sem/prov/version.
"""
from dataclasses import dataclass
from collections import OrderedDict
from types import SimpleNamespace
from time import perf_counter
from ..hkb.contract import Observation,require,encode
from ..hkb.body import _id
from ..purple_hkb_deep_law_jan01.histories import FEATURES
from ..purple_hkb_deep_law_jan01.law import HistoryIndex
from ..purple_hkb_fast_tape_jan01.law import TapeLaw
from ..purple_hkb_same_owner_tape_jan01.observer import derive
from ..purple_hkb_persistent_sole_jan01.transition import Transition
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_persistent_shared_jan01.body import Body
from ..purple_shared_law_jan01.exchange import attach,binding,scope,H
@dataclass(frozen=True,slots=True)
class Pin:
    owner:int;guard:int;state:int;epoch:int;root:bytes;journal:int

def pin(g):
    require(g.guard.current(),'unmanaged source');s=g.owner._atlas._state
    return Pin(id(g.owner),id(g.guard),id(s),s.epoch,s.seal,len(g.owner._journal))

def history_seal(hist,p,journal_sha):
    return H(encode([p.root.hex(),p.epoch,p.journal,journal_sha,hist.capacity,hist.overflow,sorted(hist.targets)]))

@dataclass(frozen=True,slots=True)
class ScopeEntry:
    pin:tuple
    groups:frozenset
    entities:frozenset
    events:frozenset
    cells:frozenset
    proof:str
    counts:tuple
    semantic:str
    provenance:str
    version:int
    seal:str
    def data(self):return dict(groups=self.groups,entities=self.entities,events=self.events,cells=self.cells,proof=self.proof,counts=dict(self.counts),semantic=self.semantic,provenance=self.provenance,version=self.version)
    def checksum(self):return H(encode([self.proof,self.counts,self.semantic,self.provenance,self.version,sorted(self.groups),sorted(self.entities),sorted(self.events),sorted(self.cells)]))
    @classmethod
    def make(cls,pin,d):
        x=cls(pin,*(frozenset(d[k])for k in ('groups','entities','events','cells')),d['proof'],tuple(sorted(d['counts'].items())),d['semantic'],d['provenance'],d['version'],'')
        from dataclasses import replace
        return replace(x,seal=x.checksum())

def target(owner,row):
    if not row.predicate.startswith('act-'):return None
    a,b=owner.roles[row.predicate];return (row.scope,row.context,row.time,row.predicate,a,row.left,b)

class MetadataCache:
    def __init__(self,body,budget=512<<10):
        require(type(budget)is int and 0<=budget<=2<<20,'bounded metadata cache');g,t=attach(body);self.body=body;self.g=g;self.t=t;self.budget=budget;self.current_pin=None;self.history=None;self.history_seal=None;self.disabled_pin=None;self.journal_sha=None;self.scopes=OrderedDict();self.stats={};self.refresh='unbuilt'
    def count(self,k,v=1):self.stats[k]=self.stats.get(k,0)+v
    def size(self):
        vals=(None if self.history is None else(self.history.targets,self.history.overflow,self.history.capacity),self.history_seal,self.journal_sha,self.current_pin,self.disabled_pin,self.scopes)
        return heap(vals)
    def _record(self):
        self.stats['peak_retained']=max(self.stats.get('peak_retained',0),self.size())
    def retire(self,reason):
        self.current_pin=None;self.history=None;self.history_seal=None;self.journal_sha=None;self.scopes.clear();self.refresh=str(reason);self.count('retired')
    def _scope_pin(self,law):
        if not self.t.law_ready(law):return None
        t=self.t.tape;root=t.roots[FEATURES.index(law.feature)];s,p,v=t.roots_for(law.feature)
        return (id(t),id(root),law.feature,s,p,v,law.digest)
    def _prune(self):
        t=self.t.tape
        for f,entry in tuple(self.scopes.items()):
            k=entry.pin
            if t is None or not t.current() or k[:6]!=(id(t),id(t.roots[FEATURES.index(f)]),f,*t.roots_for(f)):self.scopes.pop(f);self.count('scope_retired')
    def rebuild(self):
        t=perf_counter();g,x=attach(self.body);require(g is self.g and x is self.t,'foreign cache owner');p=pin(g);hist=HistoryIndex.issue(g.owner,capacity=4096);sha=binding(g)['journal_sha'];require(hist.current()and pin(g)==p,'source changed during cache rebuild')
        self.retire('cold rebuild');self.current_pin=p;self.history=hist;self.history_seal=history_seal(hist,p,sha);self.journal_sha=sha;self.disabled_pin=None;self.count('cold_build');self.count('journal_scanned',p.journal);self.count('cold_ms',(perf_counter()-t)*1e3)
        if self.size()>self.budget:self.retire('metadata cap');self.disabled_pin=p;self.count('budget_fallback');return hist,sha,p
        self.refresh='cold';self._record();return hist,sha,p
    def source(self):
        g,x=attach(self.body);require(g is self.g and x is self.t,'foreign cache owner');p=pin(g)
        if self.current_pin!=p or self.history is None or not self.history.current():
            if self.current_pin is not None:self.count('missed_transition')
            return self.rebuild()
        if type(self.history)is not HistoryIndex or self.history.owner is not g.owner or self.history.capacity!=4096 or self.history_seal!=history_seal(self.history,p,self.journal_sha):
            self.retire('forged history metadata');self.count('history_corruption');return self.rebuild()
        self.count('source_hit');return self.history,self.journal_sha,p
    def ensure(self):
        if self.budget<4096:self.count('budget_bypass');return False
        p=pin(self.g)
        if self.disabled_pin==p:self.count('budget_bypass');return False
        self.source();return self.current_pin is not None
    def binding(self):
        hist,sha,p=self.source();g=self.g;ep,gen,root=g._state();require(pin(g)==p and hist.current(),'source changed during binding')
        return dict(owner=g.owner._owner.namespace,epoch=ep,generation=gen,source_directory=root,atlas_root=p.root.hex(),journal_sha=sha,state='current'if gen is not None else'pending')
    def get_scope(self,law):
        # Never use this cache when the current source, exact tape, or law
        # capability is not live. Source-only epoch change is independently
        # consumed before reuse; no old numeric or result stored.
        self.source();k=self._scope_pin(law)
        if k is None:return None
        f=law.feature;found=self.scopes.get(f)
        if found is not None and type(found)is ScopeEntry and found.pin==k and found.seal==found.checksum():
            self.scopes.move_to_end(f);self.count('scope_hit');return found.data()
        if found is not None:self.scopes.pop(f);self.count('scope_retired')
        t=perf_counter();d=scope(self.t.tape,law);self.count('scope_build');self.count('scope_ms',(perf_counter()-t)*1e3)
        # Scope sets are immutable metadata only. Internal cache is not peer
        # authority; no mutable source/geometry stored here.
        d={k0:frozenset(v)if isinstance(v,set)else dict(v)if isinstance(v,dict)else v for k0,v in d.items()};require(self._scope_pin(law)==k,'law changed during scope build')
        if self.current_pin is None:return d
        self.scopes[f]=ScopeEntry.make(k,d)
        while self.scopes and self.size()>self.budget:self.scopes.popitem(last=False);self.count('scope_evicted')
        self._record();return d
    def advance(self,prior,d):
        """Consume actual source transition; prior immutable state is a local
        transaction stack argument only, never retained by this cache."""
        t=perf_counter();g=self.g;p=self.current_pin
        try:
            require(p is not None and type(self.history)is HistoryIndex and self.history.owner is g.owner and self.history.atlas is g.owner._atlas and self.history.epoch==p.epoch and self.history_seal==history_seal(self.history,p,self.journal_sha) and id(prior)==p.state and prior.epoch==p.epoch and prior.seal==p.root,'no exact prior cached source')
            require(type(d)is Transition and d.gate is g and d.current() and d.prior_state_id==p.state and d.prior_root==p.root and d.prior_epoch==p.epoch and d.prior_journal_len==p.journal,'missed or forged source transition')
            events,transient,_,_=derive(SimpleNamespace(owner=g.owner,state=prior),d)
            # Exact actual append-only suffix; never rely on caller's dirty
            # events to infer which target was registered or suppressed.
            keys=set(self.history.targets);overflow=self.history.overflow;n=0;added=0
            for op,raw in g.owner._journal[p.journal:d.current_journal_len]:
                n+=1
                if op=='write':
                    row=Observation.parse(raw,g.owner.parameters);require(_id(row.scope,row.event)in events,'omitted exact write event');k=target(g.owner,row)
                    if k is not None and k not in keys:
                        if len(keys)>=4096:overflow=True
                        else:keys.add(k);added+=1
                else:require(op=='revoke','actual journal operation')
            p2=pin(g);require(d.current()and n==d.writes and p2.epoch==d.current_epoch and p2.journal==d.current_journal_len,'source changed during incremental cache')
            sha=binding(g)['journal_sha'];hist=HistoryIndex(g.owner,g.owner._atlas,p2.epoch,frozenset(keys),overflow,4096);require(hist.current()and pin(g)==p2,'source changed during cache publication')
            self.current_pin=p2;self.history=hist;self.history_seal=history_seal(hist,p2,sha);self.journal_sha=sha;self.disabled_pin=None;self._prune();self.count('incremental');self.count('journal_scanned',n);self.count('suffix_additions',added);self.count('transient_aba',int(transient));self.count('incremental_ms',(perf_counter()-t)*1e3)
            if self.size()>self.budget:self.retire('metadata cap');self.disabled_pin=p2;self.count('budget_fallback');return False
            self.refresh='incremental';self._record();return True
        except (ValueError,TypeError,AttributeError,KeyError)as exc:
            self.retire(exc);self.count('transition_refused');return False
    def transact(self,ops):
        # Prime metadata at the exact current source before writing. Retain
        # old state only across the common actual source CAS/derived closure.
        ready=self.ensure();g=self.g;prior=g.owner._atlas._state;old=pin(g);change=self.body.write(ops);change=change[0]if type(self.body)is not Body else change
        new=pin(g)
        if old!=new and ready:self.advance(prior,g.transition)
        else:require(self.current_pin in (None,old),'unexpected unchanged source')
        return change
    def accounting(self):
        return dict(budget=self.budget,metadata_heap=self.size(),history_keys=len(self.history.targets)if self.history else 0,scope_features=list(self.scopes),refresh=self.refresh,stats=dict(self.stats))

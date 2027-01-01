"""Detached COW source/fact view transition, no current source permit issued."""
from dataclasses import dataclass
from types import MappingProxyType
from collections import defaultdict
import proposal as p
from pilot_scope import Registry,LiteralOccurrence
from native_flat_scope import require
from prepared_fact_view import OccurrenceWindow,FactEvidenceWindow,valid_fact,evidence,identity
from memo_fact_pin import MemoStrictFactView,pins

def clone_registry(reg):
    require(type(reg)is Registry,'exact registry clone')
    out=Registry(reg.cap);out._occ=dict(reg._occ);out._source=dict(reg._source);out._revoked=set(reg._revoked);out.epoch=reg.epoch
    return out
def clone_facts(facts):
    facts._check();require(not facts._issued,'no outstanding source capability at detached transition')
    out=p.FactSlotRegistry(clone_registry(facts.sources),cap=facts.cap);out._obs=dict(facts._obs);out._source_group=dict(facts._source_group);out.epoch=facts.epoch
    return out
def obs_slots(o):
    g,r,c=o.receipts;return ((g.key,c.identity,'partner'),(r.key,c.identity,'partner'))
def obs_sources(o):return {(r.scope,r.source_id)for r in o.receipts}
def directories(facts):
    src=defaultdict(set);slot=defaultdict(set)
    for k,o in facts._obs.items():
        for z in obs_sources(o):src[z].add(k)
        for z in obs_slots(o):slot[z].add(k)
    return {k:frozenset(v)for k,v in src.items()},{k:frozenset(v)for k,v in slot.items()}
def recalc_slot(facts,source,slot,annotations):
    pos=defaultdict(list);neg=defaultdict(list)
    for k in annotations:
        o=facts._obs[k]
        if not valid_fact(source,o)or o.status=='unknown':continue
        g,r,c=o.receipts
        for a,b in ((g,r),(r,g)):
            if (a.key,c.identity,'partner')==slot:
                (pos if o.status=='positive'else neg)[b.key].append(o)
    return evidence(pos,neg) if pos or neg else None

@dataclass(frozen=True,slots=True)
class Snapshot:
    strict:MemoStrictFactView;sources:object;slots:object
    @property
    def facts(self):return self.strict.view.facts
    @property
    def query(self):return self.strict.view.query.registry
    def check(self):self.strict.check()

class DeltaFactView:
    def __init__(self,facts,query,*,incremental=True):
        require(type(incremental)is bool and facts.sources is not query and not facts._issued,'detached distinct registries and no issued capability')
        f=clone_facts(facts);q=clone_registry(query);s,t=directories(f);self.incremental=incremental
        self.snapshot=Snapshot(MemoStrictFactView.build(f,q),MappingProxyType(s),MappingProxyType(t))
    def qualify(self,*args):return self.snapshot.strict.qualify(*args)
    def apply(self,kind,value,*,fault=False):
        old=self.snapshot;old.check();require(not old.facts._issued and type(fault)is bool,'detached transition without capabilities')
        f=clone_facts(old.facts);q=clone_registry(old.query);s=dict(old.sources);t=dict(old.slots);affected=set()
        if kind in ('fact_add','fact_revoke','query_add','query_revoke'):
            reg=f.sources if kind.startswith('fact')else q
            if kind.endswith('add'):
                require(type(value)is LiteralOccurrence,'exact typed source update');key=(value.scope,value.source_id);before=reg.epoch;reg.add(value)
            else:
                r=reg._occ.get(value);require(r is not None,'known source occurrence');key=(r.scope,r.source_id);before=reg.epoch;reg.revoke(value)
            if before==reg.epoch:return dict(status='noop',affected_annotations=0,affected_slots=0)
            if kind.startswith('fact'):affected.update(s.get(key,()))
        elif kind=='observe':
            require(type(value)is p.FactObservation,'exact typed source observation')
            if not f.observe(value):return dict(status='noop',affected_annotations=0,affected_slots=0)
            k=value.annotation_id;affected.add(k)
            for z in obs_sources(value):s[z]=s.get(z,frozenset())|{k}
            for z in obs_slots(value):t[z]=t.get(z,frozenset())|{k}
        else:raise ValueError('unsupported explicit detached fact delta')
        touched={z for k in affected for z in obs_slots(f._obs[k])}
        if self.incremental:
            src=OccurrenceWindow.build(f.sources);qs=OccurrenceWindow.build(q);slots=dict(old.strict.view.slots)
            for z in touched:
                d=recalc_slot(f,src,z,t[z])
                if d is None:slots.pop(z,None)
                else:slots[z]=d
            view=FactEvidenceWindow(f,f.epoch,src,qs,identity(),f._obs,len(f._obs),MappingProxyType(slots));view.check()
            nxt=MemoStrictFactView(view,pins(f,q),identity());nxt.check()
        else:nxt=MemoStrictFactView.build(f,q)
        candidate=Snapshot(nxt,MappingProxyType(s),MappingProxyType(t));candidate.check();old.check()
        if fault:raise RuntimeError('explicit staged detached rollback')
        self.snapshot=candidate
        return dict(status='committed',affected_annotations=len(affected),affected_slots=len(touched),total_annotations=len(f._obs),total_slots=len(candidate.strict.view.slots))

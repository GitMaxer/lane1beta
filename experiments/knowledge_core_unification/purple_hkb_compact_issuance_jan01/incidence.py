"""Compact independent event membership; guarded authoritative preimage for direct postings.

No second all-address posting table: read the old values of touched keys from
the previously certified and exclusive guarded source before each operation.
We still retain exact event->current source Pin references as independent completeness
witness (canonical Pins are references to authority-owned immutable objects).
"""
from collections import Counter
from hashlib import sha256
from ..hkb.body import KnowledgeBody,_id
from ..hkb.contract import Observation,require
from ..purple_hkb_delta_issuance_jan01.inventory import validate_event_witnesses

def eid(row):return _id(row.scope,row.event)

def compact_inventory(owner):
    """Streaming full-bootstrap check, keeping only event->source references.

    Exact active receipt, chart membership and event/posting cardinality
    checks independently forbid both omissions and extra rows. Per-event
    counters are dropped immediately: no second full posting/event table.
    """
    require(type(owner)is KnowledgeBody,"typed KnowledgeBody required")
    atlas=owner._atlas;atlas._check(owner._owner);epoch=atlas.epoch
    require(len(owner._active)==len(atlas._sources) and all(s in atlas._sources for s in owner._active),
            "unregistered active source inventory")
    raw_bytes=0
    for sid,(pin,row) in owner._active.items():
        entry=atlas._sources[sid];record=entry.record
        require(entry.pin is pin and atlas.current(owner._owner,pin) and atlas._heads.get(sid) is entry,
                "stale active source pin/head")
        require(record.source_id==sid==row.source==pin.source_id and row.revision==record.revision==pin.revision
                and row.group==record.group==pin.group,"changed source receipt metadata")
        require(sha256(record.raw).hexdigest()==pin.raw_sha and atlas._claim_digest(record)==pin.claim_sha,
                "changed exact source receipt")
        require(Observation.parse(record.raw,owner.parameters)==row,"raw source annotation disagreement")
        require(owner._source(row,record.raw)==record,"typed source claim disagreement")
        require(sid in owner._members.get(row.chart_key,()),"incomplete source membership")
        raw_bytes+=len(record.raw)
    require(all(owner._members.values()) and sum(map(len,owner._members.values()))==len(owner._active),
            "incomplete source membership")
    sources={};pairs=0;source_count=0
    for key,witnesses in atlas._index.items():
        if type(key)is not tuple or len(key)!=2 or key[0]!="event":continue
        event=key[1]
        ids=tuple(sorted(w.pin.source_id for w in witnesses))
        require(bool(ids) and len(ids)==len(set(ids)),"incomplete Atlas event witness inventory")
        validate_event_witnesses(owner,event,ids)
        require(owner._counts.get(event,0)==len(ids),"incomplete Atlas event witness inventory")
        counts=Counter()
        for sid in ids:
            row=owner._active[sid][1]
            require(eid(row)==event,"displaced or replaced exact Atlas event witness")
            counts.update(owner._keys(row))
        for k,count in counts.items():
            require(owner._postings.get(k,{}).get(event,0)==count,"incomplete source incidence")
        pairs+=len(counts);source_count+=len(ids);sources[event]=tuple(owner._active[sid][0] for sid in ids)
    require(source_count==len(owner._active) and len(sources)==len(owner._counts),"incomplete Atlas event witness inventory")
    require(all(owner._postings.values()) and sum(map(len,owner._postings.values()))==pairs,
            "incomplete source incidence")
    require(atlas.epoch==epoch,"concurrent source mutation")
    return sources,dict(source_rows=len(owner._active),raw_bytes_checked=raw_bytes,
                        events_checked=len(sources),event_index_keys=len(sources))

class Incidence:
    __slots__=("owner","sources","metrics")
    def __init__(self,owner):
        self.owner=owner
        self.sources,self.metrics=compact_inventory(owner)
    def stage(self):return Delta(self)

class Delta:
    def __init__(self,base):
        self.base=base;self.postings={};self.sources={};self.members={};self.affected=set()
    @property
    def owner(self):return self.base.owner
    def capture(self,*rows):
        # The owner is already exclusively guarded, but hasn't yet executed
        # this source operation. For each direct key store its trusted old
        # posting count only once. Subsequent touches evolve that same image.
        for row in rows:
            if row is None:continue
            for k in self.owner._keys(row):
                if k not in self.postings:self.postings[k]=Counter(self.owner._postings.get(k,{}))
            if row.chart_key not in self.members:self.members[row.chart_key]=set(self.owner._members.get(row.chart_key,()))
            e=eid(row)
            if e not in self.sources:
                self.sources[e]={p.source_id:p for p in self.base.sources.get(e,())}
            ids=self.sources[e]
            validate_event_witnesses(self.owner,e,ids)
            require(self.owner._counts.get(e,0)==len(ids),"old event count disagreement")
            require(all(self.owner._active[s][0] is pin for s,pin in ids.items()),"old exact source pin disagreement")
            # Verify reverse dependency closure over independently committed
            # source IDs, not inferred from the (possibly changed) Atlas event.
            for sid in ids:self.affected.update(self.owner._keys(self.owner._active[sid][1]))
    def posting(self,k):return self.postings.get(k,self.owner._postings.get(k,{}))
    def touch(self,row,delta):
        e=eid(row);ids=self.sources[e];members=self.members[row.chart_key]
        if delta==1:
            require(row.source not in ids and row.source not in members,"duplicate incidence source")
            ids[row.source]=self.owner._active[row.source][0];members.add(row.source)
        else:
            require(row.source in ids and row.source in members,"missing incidence source")
            del ids[row.source];members.remove(row.source)
        for k in self.owner._keys(row):
            h=self.postings[k];h[e]+=delta
            require(h[e]>=0,"incidence underflow")
            if h[e]==0:del h[e]
            self.affected.add(k)
    def validate(self):
        for k,v in self.postings.items():
            require(dict(v)==dict(self.owner._postings.get(k,{})),"changed source incidence disagreement")
        for chart,ids in self.members.items():
            require(ids==set(self.owner._members.get(chart,())),"changed chart membership disagreement")
        for e,ids in self.sources.items():
            require(self.owner._counts.get(e,0)==len(ids),"changed event count disagreement")
            validate_event_witnesses(self.owner,e,ids)
            require(all(self.owner._active[s][0] is pin for s,pin in ids.items()),"changed exact source pin disagreement")
            for sid in ids:self.affected.update(self.owner._keys(self.owner._active[sid][1]))
        require(len(self.owner._active)==len(self.owner._atlas._sources),"unregistered source count")
    @staticmethod
    def rollback_publish(undo):
        for target,k,present,prior in reversed(undo):
            if present:target[k]=prior
            else:target.pop(k,None)
    def publish(self):
        undo=[];target=self.base.sources
        try:
            for e,ids in self.sources.items():
                undo.append((target,e,e in target,target.get(e)))
                if ids:
                    canonical=self.owner._atlas._sources[next(iter(ids))].record.observations[0].event_id
                    require(canonical==e,"source event ID")
                    target[canonical]=tuple(pin for _,pin in sorted(ids.items()))
                else:target.pop(e,None)
        except Exception:
            self.rollback_publish(undo);raise
        return undo

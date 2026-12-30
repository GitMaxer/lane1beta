"""Disposable SAME-owner exact fork of actual captured fact-sidecar state.
No external trace deserialization, no source epoch rewind, no live publication.
Restores immutable references captured by genuine teacher invocations on this
exact owner only. Fail-stop if source registry or declaration map changed.
"""
from collections import defaultdict
from dataclasses import dataclass
import hashlib,json
from native_flat_scope import require,pin,trace_pin
from pilot_scope import capture_bank
from reader import ReadLease
from ziwago.organism.trainer_handoff import data_sha256

def _hash(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),default=repr).encode()).hexdigest()
def _registry(reg):
    return (reg.epoch,tuple((k,r.scope,r.source_id,r.revision,r.raw_sha,r.role,r.identity,r.start,r.end)for k,r in reg._occ.items()),tuple(reg._source.items()),tuple(sorted(reg._revoked)))
def _source(b):
    return (_registry(b.query_registry),_registry(b.fact_sources),b.fact_registry.epoch,tuple(b.fact_registry._source_group.items()),tuple(b.fact_registry._obs.items()),tuple(b.index._decl.items()),frozenset(b.index._ambiguous))
def _side(b):
    i=b.index;f=b.tracebank
    return dict(rows=[(r.receipt.occurrence_id,r.query.tolist())for r in b.rows],observed=[(k,o.annotation_id,o.row,o.cue.declaration_key,o.status)for k,o in i._observed.items()],facts=[(k,[o.annotation_id for o in v])for k,v in i._facts.items()],slots=[(k,[o.annotation_id for o in v])for k,v in i._slots.items()],events=[(k,e.annotation_id,e.cue.declaration_key,e.row,e.payload,e.native_status,e.global_trace_before,e.global_trace_after)for k,e in f._events.items()],trace_facts=[(k,[e.event_id for e in v])for k,v in f._facts.items()],counts=f.counts(),events_counter=b.events)

def side_digest(b):return _hash(_side(b))
class BridgeCheckpoint:
    def __init__(self,core,bridge):
        require(bridge.core is core and bridge.active is None and not bridge.tracebank.active and not bridge.tracebank.quarantined and not bridge.fact_registry._issued,'checkpoint requires quiescent exact owner')
        self.core=core;self.b=bridge;self.source=_source(bridge);i=bridge.index;f=bridge.tracebank
        self.snapshot=core.export_runtime_state();self.owner=pin(core);require(data_sha256(self.snapshot)==self.owner,"checkpoint export not exact");self.bank=capture_bank(bridge.ro).digest();self.trace=trace_pin(bridge.ro);self.side=side_digest(bridge)
        self.rows=bridge.rows;self.observed=dict(i._observed);self.facts={k:tuple(v)for k,v in i._facts.items()};self.slots={k:tuple(v)for k,v in i._slots.items()};self.events=dict(f._events);self.tracefacts=dict(f._facts);self.cells=f._cells;self.epoch=f.epoch;self.event_count=bridge.events
        require(all(not r.query.flags.writeable for r in self.rows),'mutable actual row witness')
        with ReadLease(bridge.ro,bridge.pilot,bridge.rows):pass
    def restore(self):
        b=self.b;i=b.index;f=b.tracebank
        require(b.core is self.core and b.active is None and not f.active and not f.quarantined and not b.fact_registry._issued and _source(b)==self.source,'source or active authority changed: refuse fork restore')
        self.core.load_runtime_state(self.snapshot,remove_missing_attributes=True,_transactional=False);require(self.core.dendritic_plateau_readout is b.ro and pin(self.core)==self.owner,'native owner restore failed')
        b.rows=self.rows;i._observed=dict(self.observed);i._facts=defaultdict(list,{k:list(v)for k,v in self.facts.items()});i._slots=defaultdict(list,{k:list(v)for k,v in self.slots.items()});f._events=dict(self.events);f._facts=dict(self.tracefacts);f._cells=self.cells;f.epoch=self.epoch;b.events=self.event_count
        require(_source(b)==self.source and side_digest(b)==self.side and capture_bank(b.ro).digest()==self.bank and trace_pin(b.ro)==self.trace,'actual sidecar/owner fork mismatch')
        with ReadLease(b.ro,b.pilot,b.rows):pass
        f._check(b.ro);return dict(owner_sha=self.owner,sidecar_sha=self.side,bank_sha=self.bank,trace_sha=self.trace)

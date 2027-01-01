"""Non-mutating exact source/Atlas consistency check for complete issuance.

Checks accidental omission, displacement, stale receipt and raw annotation
disagreement. Owner, Atlas implementation and Python process remain trusted;
hashes/identity are not external signatures or protection from code execution.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass
from hashlib import sha256
from ..hkb.body import KnowledgeBody,_id
from ..hkb.contract import Observation,require

def validate_event_witnesses(owner,event_id,source_ids):
    expected=set(source_ids)
    ev=owner._atlas.event(owner._owner,event_id)
    evidence=[w for variant in ev.variants for w in variant.evidence]
    require(len(evidence)==len(expected) and {w.pin.source_id for w in evidence}==expected,
            "incomplete Atlas event witness inventory")
    for w in evidence:
        sid=w.pin.source_id
        require(sid in owner._active and sid in owner._atlas._sources and owner._active[sid][0] is w.pin
                and owner._atlas.current(owner._owner,w.pin),"stale or foreign Atlas event witness")
        entry=owner._atlas._sources[sid]
        # The event object in the index must be the one held by the current
        # exact source record, not another event with the same receipt pin.
        require(entry.pin is w.pin and len(entry.record.observations)==1 and
                w.observation is entry.record.observations[0] and w.observation.event_id==event_id,
                "displaced or replaced exact Atlas event witness")

@dataclass
class Inventory:
    postings:dict
    events:dict
    sources:dict
    metrics:dict

def validate_atlas_inventory(owner):
    """Validate all live sources and event evidence without mutating owner.

    Independently parse each actual registered raw source and compare to
    KnowledgeBody annotation; verify pin, typed claim and current head,
    exact source/event membership, incidence counts, no extra event index
    entries. Return *only* derived incidence metadata, no field values.
    """
    require(type(owner)is KnowledgeBody,"typed KnowledgeBody required")
    atlas=owner._atlas
    atlas._check(owner._owner);epoch=atlas.epoch
    require(set(owner._active)==set(atlas._sources),"unregistered active source inventory")
    postings=defaultdict(Counter);events=defaultdict(Counter);sources=defaultdict(set);members=defaultdict(set)
    byte_count=0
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
        byte_count+=len(record.raw)
        event=_id(row.scope,row.event);sources[event].add(sid);members[row.chart_key].add(sid)
        for k in owner._keys(row):postings[k][event]+=1;events[event][k]+=1
    require({k:dict(v) for k,v in postings.items()}=={k:dict(v) for k,v in owner._postings.items()},
            "incomplete source incidence")
    require(dict(owner._counts)=={e:len(ids) for e,ids in sources.items()},"incomplete event counts")
    require({k:set(v) for k,v in owner._members.items()}==dict(members),"incomplete source membership")
    event_keys={k[1] for k in atlas._index if type(k)is tuple and len(k)==2 and k[0]=="event"}
    require(event_keys==set(sources),"unregistered Atlas event index")
    for event,ids in sources.items():validate_event_witnesses(owner,event,ids)
    require(atlas.epoch==epoch,"concurrent source mutation")
    return Inventory(dict(postings),dict(events),dict(sources),dict(source_rows=len(owner._active),raw_bytes_checked=byte_count,
                                                           events_checked=len(sources),event_index_keys=len(event_keys)))

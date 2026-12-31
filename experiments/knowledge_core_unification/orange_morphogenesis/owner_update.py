"""Single-writer HKB mutation + localized morphogenesis, no persistent extra index.

Unlike Snapshot.refresh (which tolerates arbitrary already-committed source
updates), this route MUST own the single change.  It derives the old and new
event cohorts from the actual current Atlas, then executes the existing
KnowledgeBody write/revoke itself.  The caller cannot supply dirty hints.
If the write succeeds and M publication fails, the old M remains stale:
the committed source must be recovered by a fresh Memory.acquire, not rolled
back by this derived memory layer.
"""
from __future__ import annotations
from dataclasses import dataclass

from ..hkb.body import KnowledgeBody, _id, _receipt
from ..hkb.contract import Observation, require
from ..hkb.superposition import Memory
from .local_refresh import _local


def _owner(m):
    require(type(m) is Memory and type(m.owner) is KnowledgeBody
            and m.current() and m.content_current(), "current intact owner M required")
    return m.owner


def _keys(body,event_ids,predicates):
    dirty=set()
    for eid in sorted(event_ids):
        ev=body._atlas.event(body._owner,eid)
        for _,row in body._members_of(ev):
            if row.predicate not in predicates:continue
            pair=body.roles[row.predicate]
            for k in body._keys(row):
                dirty.add(k+(pair[1] if k[4]==pair[0] else pair[0],))
    return dirty


@dataclass(frozen=True)
class Updated:
    memory: Memory
    change: object
    mode: str
    dirty_addresses: int
    factual_reads: int
    reused_pages: int
    rebuilt_pages: int


def _publish(m, event_ids, before, change, max_fragmentation):
    body=m.owner;epoch=body._atlas.epoch
    if change.operation=="replay":
        require(epoch==m.epoch,"concurrent replay")
        return Updated(m,change,"noop",0,0,len(m.pages),0)
    require(epoch==m.epoch+1,"unexpected source epoch delta; full reacquire required")
    dirty=before | _keys(body,event_ids,m.predicates)
    new, mode, reads, reused, rebuilt=_local(m,epoch,dirty,max_fragmentation)
    return Updated(new,change,mode,len(dirty),reads,reused,rebuilt)


def write(m, packet, *, expected_prior=None, max_fragmentation=2):
    body=_owner(m)
    require(type(max_fragmentation) is int and 1<=max_fragmentation<=8,
            "fragmentation budget")
    row=Observation.parse(packet,body.parameters)
    ids={_id(row.scope,row.event)}
    prior=body._active.get(row.source)
    if prior:ids.add(_id(prior[1].scope,prior[1].event))
    before=_keys(body,ids,m.predicates)
    require(body._atlas.epoch==m.epoch,"concurrent source update")
    change=body.write(packet,expected_prior=expected_prior)
    return _publish(m,ids,before,change,max_fragmentation)


def revoke(m, receipt, *, max_fragmentation=2):
    body=_owner(m)
    require(type(max_fragmentation) is int and 1<=max_fragmentation<=8,
            "fragmentation budget")
    require(type(receipt) is tuple and len(receipt)==5,"exact receipt required")
    previous=body._active.get(receipt[0])
    require(previous is not None and _receipt(previous[0])==receipt,"stale receipt")
    row=previous[1]
    ids={_id(row.scope,row.event)}
    before=_keys(body,ids,m.predicates)
    require(body._atlas.epoch==m.epoch,"concurrent source update")
    change=body.revoke(receipt)
    return _publish(m,ids,before,change,max_fragmentation)

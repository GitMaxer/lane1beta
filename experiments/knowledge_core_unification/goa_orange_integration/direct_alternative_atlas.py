"""Explicit current direct HKB alternatives, never infer paths or unique fact."""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.body import KnowledgeBody,_id,_receipt
from ..hkb.contract import Query,encode

@dataclass(frozen=True)
class DirectAlternative:
    identity:str
    events:tuple
    pins:tuple
    groups:tuple
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class DirectAlternatives:
    namespace:str
    query_sha:str
    frame_sha:str|None
    source_status:str
    status:str
    alternatives:tuple
    pins:tuple
    model_sha:str|None
    source_calls:int
    event_checks:int
    source_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def current_direct_alternatives(body,*,namespace,packet,max_events=16):
    if type(body)is not KnowledgeBody or type(namespace)is not str or type(packet)is not bytes or len(packet)>1<<20 or type(max_events)is not int or not 1<=max_events<=128:raise ValueError('bounded explicit direct source query')
    q=Query.parse(packet);wire=q.wire();query_sha=sha256(wire).hexdigest()
    if len(q.orientations)!=1 or q.uncertain:raise ValueError('single explicit direct role orientation')
    frame=None;checks=0
    def finish(status,alternatives=(),model=None):
        return DirectAlternatives(namespace,query_sha,sha256(frame.wire()).hexdigest()if frame is not None else None,frame.status if frame is not None else 'unread',status,tuple(alternatives),frame.pins if frame is not None else (),model,int(frame is not None),checks,len(wire)+len(frame.wire())if frame is not None else 0)
    if body._owner.namespace!=namespace:return finish('foreign_namespace')
    o=q.orientations[0];roles=body.roles.get(o.predicate)
    if roles is None or (o.from_role,o.to_role)not in (roles,roles[::-1]):return finish('wrong_typed_direction')
    before=len(body._journal);frame=body.read(wire)
    if frame.query_sha!=query_sha or frame.status not in ('observed','ambiguous'):return finish('source_'+frame.status)
    if not 1<=len(frame.events)<=max_events:return finish('event_budget_refused')
    # Only event IDs already returned by one explicit direct read;
    # no graph traversal, no postings expansion or guessed endpoint.
    by={};all_pins=[]
    for event in frame.events:
        view=body._atlas.event(body._owner,_id(q.scope,event));checks+=1
        if view.status!='observed' or len(view.variants)!=1 or len(view.variants[0].groups)<body._minimum:return finish('unqualified_explicit_event')
        entries=body._members_of(view);targets=set();pins=[]
        for pin,row in entries:
            if not row.present or (row.scope,row.context,row.time,row.predicate,row.event)!=(q.scope,q.context,q.time,o.predicate,event):return finish('incompatible_event_scope')
            left,right=(row.left,row.right)if o.from_role==roles[0]else(row.right,row.left)
            if left!=o.identity:return finish('incompatible_event_identity')
            targets.add(right);pins.append(_receipt(pin))
        if len(targets)!=1 or not pins:return finish('ambiguous_event_variant')
        target=next(iter(targets));entry=by.setdefault(target,[[],[],set()]);entry[0].append(event);entry[1].extend(pins);entry[2].update(p[2]for p in pins);all_pins.extend(pins)
    if tuple(sorted(all_pins))!=tuple(sorted(frame.pins))or len(body._journal)!=before:return finish('current_source_union_changed')
    alternatives=tuple(DirectAlternative(k,tuple(sorted(v[0])),tuple(sorted(v[1])),tuple(sorted(v[2])))for k,v in sorted(by.items()))
    model=sha256(encode(dict(version='goa.direct-alternatives.v1',namespace=namespace,query=query_sha,frame=sha256(frame.wire()).hexdigest(),
        alternatives=tuple((a.identity,a.events,a.pins,a.groups)for a in alternatives)))).hexdigest()
    return finish('current_explicit_alternatives',alternatives,model)

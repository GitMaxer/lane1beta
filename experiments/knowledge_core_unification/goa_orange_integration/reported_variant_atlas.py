"""Current reported HKB event variants, explicitly non-authoritative."""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.body import KnowledgeBody,_id,_receipt
from ..hkb.contract import Query,encode

@dataclass(frozen=True)
class ReportedVariant:
    event:str
    predicate:str
    scope:str
    context:str
    time:int
    left:str
    right:str
    polarity:bool
    matches_query:bool
    status:str
    groups:tuple
    declared_clusters:tuple
    pins:tuple
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ReportedVariants:
    namespace:str
    query_sha:str
    frame_sha:str|None
    source_status:str
    status:str
    variants:tuple
    pins:tuple
    policy_sha:str
    binding_sha:str|None
    source_calls:int
    event_checks:int
    source_bytes:int
    source_authenticated:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class _CapturedReportedVariants:
    result:ReportedVariants
    frame_wire:bytes|None


def current_reported_variants(body,*,namespace,packet,dependency_map=(),max_events=16,max_variants=64):
    return _current_reported_variants(body,namespace=namespace,packet=packet,dependency_map=dependency_map,max_events=max_events,max_variants=max_variants)


def _capture_current_reported_variants(body,*,namespace,packet,dependency_map=(),max_events=16,max_variants=64):
    """Call-local exact actual Frame capture, no caller-supplied receipt."""
    return _current_reported_variants(body,namespace=namespace,packet=packet,dependency_map=dependency_map,max_events=max_events,max_variants=max_variants,_capture=True)


def _current_reported_variants(body,*,namespace,packet,dependency_map=(),max_events=16,max_variants=64,_capture=False):
    if type(body)is not KnowledgeBody or type(namespace)is not str or type(packet)is not bytes or len(packet)>1<<20 or type(max_events)is not int or not 1<=max_events<=128 or type(max_variants)is not int or not 1<=max_variants<=256:raise ValueError('bounded direct reported query')
    if type(dependency_map)is not tuple or len(dependency_map)>256 or any(type(x)is not tuple or len(x)!=2 or any(type(v)is not str or not 1<=len(v)<=128 for v in x)for x in dependency_map)or len({x[0]for x in dependency_map})!=len(dependency_map):raise ValueError('bounded declared dependency map')
    mapping=dict(dependency_map);q=Query.parse(packet);wire=q.wire();query_sha=sha256(wire).hexdigest()
    if len(q.orientations)!=1 or q.uncertain:raise ValueError('single explicit direct role query')
    policy=sha256(encode(dict(version='goa.reported-variants-policy.v1',mapping=tuple(sorted(dependency_map)),max_events=max_events,max_variants=max_variants))).hexdigest()
    frame=None;captured_wire=None;checks=0
    def frame_wire():
        return captured_wire if _capture else frame.wire()
    def finish(status,variants=(),binding=None):
        result=ReportedVariants(namespace,query_sha,sha256(frame_wire()).hexdigest()if frame is not None else None,frame.status if frame is not None else 'unread',status,tuple(variants),frame.pins if frame is not None else (),policy,binding,int(frame is not None),checks,len(wire)+len(frame_wire())if frame is not None else 0)
        return _CapturedReportedVariants(result,captured_wire)if _capture else result
    if body._owner.namespace!=namespace:return finish('foreign_namespace')
    o=q.orientations[0];roles=body.roles.get(o.predicate)
    if roles is None or (o.from_role,o.to_role)not in (roles,roles[::-1]):return finish('wrong_typed_direction')
    before=len(body._journal);frame=body.read(wire)
    if _capture:captured_wire=frame.wire()
    if frame.query_sha!=query_sha or not frame.events:return finish('source_'+frame.status)
    if len(frame.events)>max_events:return finish('event_budget_refused')
    variants=[];all_pins=[]
    for event in frame.events:
        view=body._atlas.event(body._owner,_id(q.scope,event));checks+=1
        if len(variants)+len(view.variants)>max_variants:return finish('variant_budget_refused')
        for v in view.variants:
            rows=[];pins=[]
            for e in v.evidence:
                pin,row=body._active[e.pin.source_id]
                if pin is not e.pin or not body._atlas.current(body._owner,pin):return finish('stale_variant_source')
                rows.append(row);pins.append(_receipt(pin))
            if not rows:return finish('missing_variant_evidence')
            row=rows[0];sig=(row.event,row.scope,row.context,row.time,row.predicate,row.left,row.right,row.present)
            if row.event!=event or any((x.event,x.scope,x.context,x.time,x.predicate,x.left,x.right,x.present)!=sig for x in rows):return finish('inconsistent_variant_evidence')
            vr=body.roles.get(row.predicate)
            typed=vr is not None and row.predicate==o.predicate and (o.from_role,o.to_role)in (vr,vr[::-1])
            origin=row.left if typed and o.from_role==vr[0]else row.right
            matches=typed and origin==o.identity and (row.scope,row.context,row.time)==(q.scope,q.context,q.time)
            groups=tuple(sorted(set(p[2]for p in pins)));clusters=tuple(sorted({mapping[g]for g in groups if g in mapping}))
            if tuple(sorted(v.groups))!=groups:return finish('variant_group_mismatch')
            status='reported_conflicting_variant'if view.status=='conflict'else 'reported_insufficient_variant'if len(groups)<body._minimum else 'reported_absent_variant'if not row.present else 'reported_observed_variant'
            variants.append(ReportedVariant(event,row.predicate,row.scope,row.context,row.time,row.left,row.right,row.present,bool(matches),status,groups,clusters,tuple(sorted(pins))))
            all_pins.extend(pins)
    if tuple(sorted(all_pins))!=tuple(sorted(frame.pins))or len(body._journal)!=before:return finish('current_reported_source_union_changed')
    binding=sha256(encode(dict(version='goa.reported-variants-result.v1',namespace=namespace,query=query_sha,frame=sha256(frame_wire()).hexdigest(),policy=policy,
        variants=tuple((v.event,v.predicate,v.scope,v.context,v.time,v.left,v.right,v.polarity,v.matches_query,v.status,v.groups,v.declared_clusters,v.pins)for v in variants)))).hexdigest()
    return finish('current_reported_variants_only',variants,binding)

"""Read-only current HKB reported endpoint relation atlas.

Reads only explicit direct event IDs / exact current source pins. Never
reconstructs per-witness coordinates from a frame aggregate, never overrides
HKB conflict/refusal or establishes factual/source authority.
"""
from dataclasses import dataclass,field,asdict
from hashlib import sha256
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import Query,Observation,LABELS,encode,name
from ..goa_orange_integration.reported_variant_atlas import current_reported_variants,_capture_current_reported_variants
from .cross_space import _SIMPLEX
from .factorized_relation_atlas import ObservedEndpoint,HybridMaskedAtlas,ExemplarAtlas,exact_candidate_equal
from .relation_atlas_wire import pack_numeric_atlas,restore_numeric_atlas

@dataclass(frozen=True)
class ReportEndpointRequest:
    context:str
    packet:bytes
    event:str
    target_identity:str
    labels:tuple[str,...]

@dataclass(frozen=True)
class GroupReport:
    group:str
    status:str
    pins:tuple
    raw_value_sha:str|None=None
    coordinate_sha:str|None=None
    binding_sha:str|None=None

@dataclass(frozen=True)
class EndpointReportReceipt:
    context:str
    event:str
    query_sha:str
    frame_sha:str
    source_status:str
    reported_binding_sha:str
    groups:tuple[GroupReport,...]
    all_pins:tuple
    reported_value_disagreement:bool
    binding_sha:str
    source_authenticated:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ReportRead:
    status:str
    receipt:EndpointReportReceipt|None=None
    values:tuple=()
    hkb_calls:int=0
    event_checks:int=0
    raw_source_reads:int=0
    frame_bytes:int=0
    raw_source_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)

def _scope(requests):
    if type(requests)is not tuple or not 1<=len(requests)<=64 or any(type(q)is not ReportEndpointRequest for q in requests):raise ValueError('explicit bounded endpoint requests')
    if len({v.context for v in requests})!=len(requests)or len({v.event for v in requests})!=len(requests):raise ValueError('distinct explicit context/event inventory')
    common=None
    for v in requests:
        if type(v.context)is not str or type(v.event)is not str or not v.event or type(v.target_identity)is not str or not v.target_identity or type(v.labels)is not tuple or not 1<=len(v.labels)<=64 or len(set(v.labels))!=len(v.labels)or any(x not in LABELS for x in v.labels):raise ValueError('explicit endpoint schema/facets')
        name(v.context);name(v.event);name(v.target_identity)
        q=Query.parse(v.packet)
        if q.uncertain or len(q.orientations)!=1 or q.context!=v.context:raise ValueError('single explicit current endpoint context')
        o=q.orientations[0]
        if o.confidence<=0:raise ValueError('uncertain orientation')
        key=(q.scope,q.time,o.predicate,o.from_role,o.to_role,o.identity,v.target_identity,v.labels)
        if common is not None and key!=common:raise ValueError('endpoint role/identity/time/facet mismatch')
        common=key
    return common

@dataclass(frozen=True)
class _CapturedReportRead:
    read:ReportRead
    frame_wire:bytes|None


def read_report_endpoint(body,namespace,request,*,max_sources=256,allow_unavailable=False):
    return _read_report_endpoint(body,namespace,request,max_sources=max_sources,allow_unavailable=allow_unavailable)


def _capture_report_endpoint(body,namespace,request,*,max_sources=256,allow_unavailable=False):
    """Same actual read with immutable captured canonical Frame bytes."""
    return _read_report_endpoint(body,namespace,request,max_sources=max_sources,allow_unavailable=allow_unavailable,_capture=True)


def _read_report_endpoint(body,namespace,request,*,max_sources=256,allow_unavailable=False,_capture=False):
    frame_wire=None
    def finish(r):return _CapturedReportRead(r,frame_wire)if _capture else r
    if type(body)is not KnowledgeBody or body._owner.namespace!=namespace:return finish(ReportRead('foreign_namespace'))
    try:_scope((request,))
    except (ValueError,TypeError):return finish(ReportRead('invalid_endpoint_request'))
    if type(max_sources)is not int or not 1<=max_sources<=512 or type(allow_unavailable)is not bool:raise ValueError('explicit source-read budget/policy')
    q=Query.parse(request.packet);o=q.orientations[0];roles=body.roles.get(o.predicate)
    if roles is None or (o.from_role,o.to_role)not in (roles,roles[::-1]):return finish(ReportRead('wrong_typed_direction'))
    before=len(body._journal)
    if _capture:
        captured=_capture_current_reported_variants(body,namespace=namespace,packet=request.packet,max_events=2,max_variants=8)
        view=captured.result;frame_wire=captured.frame_wire
    else:view=current_reported_variants(body,namespace=namespace,packet=request.packet,max_events=2,max_variants=8)
    base=dict(hkb_calls=view.source_calls,event_checks=view.event_checks,frame_bytes=view.source_bytes);raw_reads=raw_bytes=0
    def fail(status):return finish(ReportRead(status,raw_source_reads=raw_reads,raw_source_bytes=raw_bytes,**base))
    if allow_unavailable and view.status=='source_unknown' and view.source_status=='unknown' and view.frame_sha is not None and not view.variants and not view.pins:
        # Exact observation of unavailable direct query, NOT evidence of
        # absence or expected target identity. No fabricated group rows.
        binding=sha256(encode(dict(version='goa.report-endpoint-unavailable.v1',namespace=namespace,context=request.context,event=request.event,query=view.query_sha,frame=view.frame_sha,source_status=view.source_status,target_identity=request.target_identity,labels=request.labels))).hexdigest()
        report=EndpointReportReceipt(request.context,request.event,view.query_sha,view.frame_sha,view.source_status,'',(),(),False,binding)
        return finish(ReportRead('endpoint_unavailable',report,(),**base))
    if view.status!='current_reported_variants_only':return fail(view.status)
    if view.source_status not in ('observed','insufficient_evidence')or len(view.variants)!=1:return fail('event_conflict_or_ambiguity')
    v=view.variants[0]
    target=v.right if roles[0]==o.from_role else v.left
    if not v.matches_query or not v.polarity or v.event!=request.event or target!=request.target_identity or v.status not in ('reported_observed_variant','reported_insufficient_variant'):return fail('event_identity_or_polarity_mismatch')
    if len(v.pins)>max_sources:return fail('source_budget_refused')
    if tuple(sorted(v.pins))!=tuple(sorted(view.pins)):return fail('source_union_mismatch')
    forward=roles[0]==o.from_role;indices=tuple(LABELS.index(x)for x in request.labels);groups={}
    for receipt in v.pins:
        sid=receipt[0];active=body._active.get(sid);entry=body._atlas._sources.get(sid)
        if active is None or entry is None:return fail('missing_current_source')
        pin,row=active
        if entry.pin is not pin or _receipt(pin)!=receipt or not body._atlas.current(body._owner,pin):return fail('stale_current_source')
        raw=entry.record.raw;raw_reads+=1;raw_bytes+=len(raw)
        if sha256(raw).hexdigest()!=pin.raw_sha:return fail('raw_source_hash_mismatch')
        try:exact=Observation.parse(raw,body.parameters)
        except ValueError:return fail('raw_observation_parse_refused')
        if exact!=row or (row.source,row.revision,row.group)!=(pin.source_id,pin.revision,pin.group):return fail('active_observation_mismatch')
        if (row.event,row.scope,row.context,row.time,row.predicate,row.left,row.right,row.present)!=(v.event,v.scope,v.context,v.time,v.predicate,v.left,v.right,True):return fail('incompatible_source_event')
        # Only explicit v1 simplex observations. Do not mix declared
        # spatial/ordinal partitions into this coordinate contract.
        if row.partition is not None or row.before_levels is not None or row.after_levels is not None:
            status='unsupported_spatial_source';raw_value=None
        else:
            field_values=dict(row.after if forward else row.before)
            if any(i not in field_values for i in indices):status='missing_requested_facet';raw_value=None
            else:status='complete';raw_value=tuple(field_values[i]for i in indices)
        groups.setdefault(pin.group,[]).append((receipt,status,raw_value))
    if tuple(sorted(groups))!=v.groups or len(body._journal)!=before:return fail('group_or_owner_changed')
    reports=[];vals=[];raw_signatures=set()
    for group,rr in sorted(groups.items()):
        pins=tuple(sorted(x[0]for x in rr));statuses={x[1]for x in rr};values={x[2]for x in rr if x[2]is not None};raw_signatures.update(values)
        if statuses!={'complete'}:
            status='unsupported_spatial_source'if 'unsupported_spatial_source'in statuses else'missing_requested_facet'
            reports.append(GroupReport(group,status,pins));continue
        if len(values)!=1:reports.append(GroupReport(group,'within_group_value_conflict',pins));continue
        raw_value=next(iter(values));x=(np.asarray(raw_value,float)@_SIMPLEX).reshape(-1);rvsha=sha256(encode(raw_value)).hexdigest();xsha=sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()
        # One group binding for the same actual report, not two witnesses.
        b=sha256(encode(dict(version='goa.report-endpoint-group.v1',namespace=namespace,query=view.query_sha,event=request.event,identity=request.target_identity,group=group,pins=pins,labels=request.labels,raw_value=rvsha,coordinate=xsha))).hexdigest()
        reports.append(GroupReport(group,'admitted_report',pins,rvsha,xsha,b));vals.append((group,tuple(map(float,x)),b))
    disagree=len(raw_signatures)>1
    args=dict(version='goa.report-endpoint.v1',namespace=namespace,context=request.context,event=request.event,query=view.query_sha,frame=view.frame_sha,source_status=view.source_status,reported_binding=view.binding_sha,groups=tuple(asdict(x)for x in reports),pins=view.pins,reported_value_disagreement=disagree)
    digest=sha256(encode(args)).hexdigest()
    receipt=EndpointReportReceipt(request.context,request.event,view.query_sha,view.frame_sha,view.source_status,view.binding_sha,tuple(reports),view.pins,disagree,digest)
    return finish(ReportRead('reported_endpoint_only'if vals else'no_complete_group',receipt,tuple(vals),raw_source_reads=raw_reads,raw_source_bytes=raw_bytes,**base))

@dataclass(frozen=True)
class ReportAtlasProof:
    namespace:str
    requests:tuple[ReportEndpointRequest,...]
    endpoint_receipts:tuple[EndpointReportReceipt,...]
    groups:tuple[str,...]
    min_groups:int
    capsule:bytes
    capsule_sha:str
    manifest_sha:str
    execution_permitted:bool=field(default=False,init=False)

def proof_manifest(proof):
    return encode(dict(version='goa.current-report-relation-atlas.v1',namespace=proof.namespace,min_groups=proof.min_groups,requests=tuple(dict(context=v.context,packet=Query.parse(v.packet).wire().hex(),event=v.event,target_identity=v.target_identity,labels=v.labels)for v in proof.requests),endpoint_receipts=tuple(asdict(v)for v in proof.endpoint_receipts),groups=proof.groups,capsule_sha=proof.capsule_sha))

def _records(reads,groups):
    by={g:i for i,g in enumerate(groups)};out=[]
    for r in reads:
        if r.receipt is None:continue
        for g,coord,b in r.values:
            # Both identifiers intentionally same observed source group
            # digest, not a fictional separately witnessed target source.
            out.append(ObservedEndpoint(by[g],r.receipt.context,b,b,coord))
    return tuple(out)

def _cost(reads):
    return {k:sum(getattr(r,k)for r in reads)for k in ('hkb_calls','event_checks','raw_source_reads','frame_bytes','raw_source_bytes')}

@dataclass(frozen=True)
class AtlasAcquisition:
    status:str
    proof:ReportAtlasProof|None=None
    admitted_groups:int=0
    admitted_endpoint_reports:int=0
    excluded_endpoint_groups:int=0
    model_bytes:int=0
    capsule_bytes:int=0
    proof_manifest_bytes:int=0
    hkb_calls:int=0
    event_checks:int=0
    raw_source_reads:int=0
    frame_bytes:int=0
    raw_source_bytes:int=0
    setup_ms:float=0.
    execution_permitted:bool=field(default=False,init=False)

def build_current_report_atlas(body,namespace,requests,*,min_groups=2):
    if type(body)is not KnowledgeBody or body._owner.namespace!=namespace:return AtlasAcquisition('foreign_namespace')
    if type(min_groups)is not int or not body._minimum<=min_groups<=64:raise ValueError('actual HKB group minimum required')
    try:_scope(requests)
    except (ValueError,TypeError):return AtlasAcquisition('incompatible_endpoint_inventory')
    t=perf_counter();reads=[]
    for r in requests:
        x=read_report_endpoint(body,namespace,r);reads.append(x)
        if x.status not in ('reported_endpoint_only','no_complete_group'):return AtlasAcquisition(x.status,**_cost(reads))
    groups=tuple(sorted({g.group for r in reads for g in r.receipt.groups}));
    if len(groups)>512:return AtlasAcquisition('atlas_group_budget_refused',**_cost(reads))
    records=_records(reads,groups);active={v.context for v in records}
    if len(active)<2:return AtlasAcquisition('insufficient_complete_endpoints',**_cost(reads))
    try:model=HybridMaskedAtlas(records,min_groups);cap=pack_numeric_atlas(model)
    except ValueError:return AtlasAcquisition('atlas_storage_budget_refused',**_cost(reads))
    draft=ReportAtlasProof(namespace,requests,tuple(r.receipt for r in reads),groups,min_groups,cap.wire,cap.sha,'');wire=proof_manifest(draft)
    from dataclasses import replace
    proof=replace(draft,manifest_sha=sha256(wire).hexdigest());ms=1000*(perf_counter()-t)
    return AtlasAcquisition('reported_atlas_only',proof,len(set(v.actor for v in records)),len(records),sum(g.status!='admitted_report'for r in reads for g in r.receipt.groups),model.model_bytes,len(cap.wire),len(wire),**_cost(reads),setup_ms=ms)

@dataclass(frozen=True)
class CurrentReportRelation:
    status:str
    displacement:tuple=()
    actual_groups:tuple=()
    source_pins:tuple=()
    endpoint_bindings:tuple=()
    aggregate_status:tuple=()
    reported_value_disagreement:tuple=()
    decision_sha:str|None=None
    hkb_calls:int=0
    event_checks:int=0
    raw_source_reads:int=0
    frame_bytes:int=0
    raw_source_bytes:int=0
    elapsed_ms:float=0.
    source_authenticated:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def _result(reads,records,groups,a,b,min_groups,start,model=None):
    common=_cost(reads);by={r.receipt.context:r.receipt for r in reads};x,y=by[a],by[b]
    bindings=(x.binding_sha,y.binding_sha);statuses=(x.source_status,y.source_status);disagree=(x.reported_value_disagreement,y.reported_value_disagreement)
    extras=dict(endpoint_bindings=bindings,aggregate_status=statuses,reported_value_disagreement=disagree)
    if len({r.context for r in records})<2:return CurrentReportRelation('insufficient_complete_endpoints',**common,**extras)
    actual=ExemplarAtlas(records,min_groups).query(a,b)
    if model is not None:
        try:stored=model.query(a,b)
        except ValueError:return CurrentReportRelation('stored_context_missing',**common,**extras)
        if not exact_candidate_equal(actual,stored):return CurrentReportRelation('stored_numeric_relation_mismatch',**common,**extras)
        # Compare actual current endpoint binding IDs even for reports
        # outside shared pair actor intersection; their future revision can
        # change eligibility and must not be hidden.
        if {k for k in model.evidence if k[1] in (a,b)}!={(r.actor,r.context)for r in records}:return CurrentReportRelation('stored_endpoint_inventory_mismatch',**common,**extras)
        for r in records:
            if model.evidence.get((r.actor,r.context))!=(r.source_sha,r.target_sha,r.binding_sha):return CurrentReportRelation('stored_endpoint_binding_mismatch',**common,**extras)
    ag=tuple(sorted(groups[i]for i in actual.actors))
    if actual.status!='numeric_candidate_only':return CurrentReportRelation('insufficient_shared_actual_groups',actual_groups=ag,**common,**extras,elapsed_ms=1000*(perf_counter()-start))
    lx={g.group:g for g in x.groups};ly={g.group:g for g in y.groups};pins=tuple((g,lx[g].pins,ly[g].pins)for g in ag)
    payload=dict(version='goa.current-reported-relation.v1',left=a,right=b,bindings=bindings,groups=ag,pins=pins,displacement=actual.displacement,source_status=statuses,disagreement=disagree)
    return CurrentReportRelation('reported_numeric_candidate_only',actual.displacement,ag,pins,**extras,decision_sha=sha256(encode(payload)).hexdigest(),**common,elapsed_ms=1000*(perf_counter()-start))

def direct_current_report_relation(body,namespace,left,right,*,min_groups=2):
    start=perf_counter()
    if type(body)is not KnowledgeBody or body._owner.namespace!=namespace:return CurrentReportRelation('foreign_namespace')
    if type(min_groups)is not int or not body._minimum<=min_groups<=64:raise ValueError('actual HKB minimum groups')
    try:_scope((left,right))
    except (ValueError,TypeError):return CurrentReportRelation('incompatible_endpoint_inventory')
    reads=tuple(read_report_endpoint(body,namespace,r)for r in (left,right))
    for r in reads:
        if r.status not in ('reported_endpoint_only','no_complete_group'):return CurrentReportRelation(r.status,**_cost(reads))
    groups=tuple(sorted({g.group for r in reads for g in r.receipt.groups}))
    return _result(reads,_records(reads,groups),groups,left.context,right.context,min_groups,start)

def _proof_numeric(body,proof):
    if type(body)is not KnowledgeBody or type(proof)is not ReportAtlasProof or body._owner.namespace!=proof.namespace:return 'foreign_or_invalid_proof',None
    if type(proof.min_groups)is not int or not body._minimum<=proof.min_groups<=64:return 'invalid_pair_or_policy',None
    try:
        _scope(proof.requests)
        if tuple(sorted(set(proof.groups)))!=proof.groups or sha256(proof_manifest(proof)).hexdigest()!=proof.manifest_sha:return 'invalid_proof_manifest',None
        requests={v.context:v for v in proof.requests};receipts={v.context:v for v in proof.endpoint_receipts}
        if len(proof.endpoint_receipts)!=len(proof.requests)or len(receipts)!=len(proof.requests)or set(receipts)!=set(requests):return 'invalid_pair_inventory',None
        model=restore_numeric_atlas(proof.capsule,proof.capsule_sha)
        if type(model)is not HybridMaskedAtlas or model.min_groups!=proof.min_groups or model.d!=2*len(proof.requests[0].labels):return 'invalid_numeric_capsule',None
        if proof.groups!=tuple(sorted({g.group for v in proof.endpoint_receipts for g in v.groups})):return 'invalid_group_mapping',None
        gi={g:i for i,g in enumerate(proof.groups)};expected={(gi[g.group],v.context):(g.binding_sha,g.binding_sha)for v in proof.endpoint_receipts for g in v.groups if g.status=='admitted_report'}
        if set(model.evidence)!=set(expected)or any(model.evidence[k][:2]!=v for k,v in expected.items()):return 'invalid_capsule_inventory',None
    except (ValueError,TypeError,AttributeError,KeyError):return 'invalid_proof_manifest',None
    return 'ready',(requests,receipts,model)

def project_current_report_relation(body,proof,a,b):
    start=perf_counter();status,ctx=_proof_numeric(body,proof)
    if status!='ready':return CurrentReportRelation(status)
    requests,receipts,model=ctx
    if type(a)is not str or type(b)is not str or a==b:return CurrentReportRelation('invalid_pair_or_policy')
    if a not in requests or b not in requests:return CurrentReportRelation('invalid_pair_inventory')
    # Pair-local requalification. Does not claim unrelated contexts current.
    reads=tuple(read_report_endpoint(body,proof.namespace,requests[v])for v in (a,b))
    for r,k in zip(reads,(a,b),strict=True):
        if r.status not in ('reported_endpoint_only','no_complete_group'):return CurrentReportRelation(r.status,**_cost(reads))
        if r.receipt!=receipts[k]:return CurrentReportRelation('stale_endpoint_receipt',**_cost(reads))
    try:records=_records(reads,proof.groups)
    except KeyError:return CurrentReportRelation('actual_group_mapping_mismatch',**_cost(reads))
    return _result(reads,records,proof.groups,a,b,proof.min_groups,start,model=model)

@dataclass(frozen=True)
class ReportRelationBatch:
    status:str
    results:tuple=()
    hkb_calls:int=0
    event_checks:int=0
    raw_source_reads:int=0
    frame_bytes:int=0
    raw_source_bytes:int=0
    elapsed_ms:float=0.
    execution_permitted:bool=field(default=False,init=False)

def _pairs(pairs,requests):
    if type(pairs)is not tuple or not 1<=len(pairs)<=256 or any(type(v)is not tuple or len(v)!=2 or any(type(x)is not str or x not in requests for x in v)or v[0]==v[1]for v in pairs)or len(set(pairs))!=len(pairs):raise ValueError('explicit bounded directed context pairs')
    return tuple(sorted({x for p in pairs for x in p}))

def project_current_report_relations(body,proof,pairs):
    """Call-local union of explicit endpoint reads, no persistent current
    cache. A stale context refuses exactly dependent pairs."""
    start=perf_counter();status,ctx=_proof_numeric(body,proof)
    if status!='ready':return ReportRelationBatch(status)
    requests,receipts,model=ctx
    try:keys=_pairs(pairs,requests)
    except ValueError:return ReportRelationBatch('invalid_pair_inventory')
    reads={k:read_report_endpoint(body,proof.namespace,requests[k])for k in keys};results=[]
    for a,b in pairs:
        rr=(reads[a],reads[b]);t=perf_counter()
        issue=next((v.status for v in rr if v.status not in ('reported_endpoint_only','no_complete_group')),None)
        if issue is not None:out=CurrentReportRelation(issue,**_cost(rr))
        elif any(v.receipt!=receipts[k]for v,k in zip(rr,(a,b),strict=True)):out=CurrentReportRelation('stale_endpoint_receipt',**_cost(rr))
        else:
            try:records=_records(rr,proof.groups);out=_result(rr,records,proof.groups,a,b,proof.min_groups,t,model=model)
            except KeyError:out=CurrentReportRelation('actual_group_mapping_mismatch',**_cost(rr))
        results.append((a,b,out))
    return ReportRelationBatch('reported_pair_batch_only',tuple(results),**_cost(tuple(reads.values())),elapsed_ms=1000*(perf_counter()-start))

def direct_current_report_relations(body,namespace,requests,pairs,*,min_groups=2):
    """Strong equally deduplicated direct intersection comparator."""
    start=perf_counter()
    if type(body)is not KnowledgeBody or body._owner.namespace!=namespace:return ReportRelationBatch('foreign_namespace')
    if type(min_groups)is not int or not body._minimum<=min_groups<=64:raise ValueError('actual HKB minimum groups')
    try:_scope(requests);by={v.context:v for v in requests};keys=_pairs(pairs,by)
    except (ValueError,TypeError):return ReportRelationBatch('incompatible_endpoint_inventory')
    reads={k:read_report_endpoint(body,namespace,by[k])for k in keys};results=[]
    for a,b in pairs:
        rr=(reads[a],reads[b]);t=perf_counter();issue=next((v.status for v in rr if v.status not in ('reported_endpoint_only','no_complete_group')),None)
        if issue is not None:out=CurrentReportRelation(issue,**_cost(rr))
        else:
            groups=tuple(sorted({g.group for v in rr for g in v.receipt.groups}));out=_result(rr,_records(rr,groups),groups,a,b,min_groups,t)
        results.append((a,b,out))
    return ReportRelationBatch('reported_pair_batch_only',tuple(results),**_cost(tuple(reads.values())),elapsed_ms=1000*(perf_counter()-start))

@dataclass(frozen=True)
class CompactReportAtlasProof:
    """Numerical requalification manifest, not portable source evidence.
    Full exact current endpoint reports must be re-read for every use."""
    namespace:str
    requests:tuple[ReportEndpointRequest,...]
    endpoint_bindings:tuple[tuple[str,str],...]
    groups:tuple[str,...]
    min_groups:int
    capsule:bytes
    capsule_sha:str
    manifest_sha:str
    execution_permitted:bool=field(default=False,init=False)

def compact_manifest(proof):
    return encode(dict(version='goa.compact-report-requalification.v1',namespace=proof.namespace,min_groups=proof.min_groups,requests=tuple(dict(context=v.context,packet=Query.parse(v.packet).wire().hex(),event=v.event,target_identity=v.target_identity,labels=v.labels)for v in proof.requests),endpoint_bindings=proof.endpoint_bindings,groups=proof.groups,capsule_sha=proof.capsule_sha))

def compact_report_proof(proof):
    if type(proof)is not ReportAtlasProof or sha256(proof_manifest(proof)).hexdigest()!=proof.manifest_sha:raise ValueError('explicit full numeric snapshot')
    # This operation certifies only deterministic storage integrity; no HKB
    # access. Current source report evidence is not copied into new authority.
    restore_numeric_atlas(proof.capsule,proof.capsule_sha)
    from dataclasses import replace
    draft=CompactReportAtlasProof(proof.namespace,proof.requests,tuple((r.context,r.binding_sha)for r in proof.endpoint_receipts),proof.groups,proof.min_groups,proof.capsule,proof.capsule_sha,'')
    return replace(draft,manifest_sha=sha256(compact_manifest(draft)).hexdigest())

def project_compact_current_report_relations(body,proof,pairs):
    start=perf_counter()
    if type(body)is not KnowledgeBody or type(proof)is not CompactReportAtlasProof or body._owner.namespace!=proof.namespace:return ReportRelationBatch('foreign_or_invalid_proof')
    if type(proof.min_groups)is not int or not body._minimum<=proof.min_groups<=64:return ReportRelationBatch('invalid_pair_or_policy')
    try:
        _scope(proof.requests);requests={v.context:v for v in proof.requests};bindings=dict(proof.endpoint_bindings);keys=_pairs(pairs,requests)
        if tuple(sorted(set(proof.groups)))!=proof.groups or len(proof.endpoint_bindings)!=len(requests)or set(bindings)!=set(requests)or sha256(compact_manifest(proof)).hexdigest()!=proof.manifest_sha:return ReportRelationBatch('invalid_proof_manifest')
        model=restore_numeric_atlas(proof.capsule,proof.capsule_sha)
        if type(model)is not HybridMaskedAtlas or model.min_groups!=proof.min_groups or model.d!=2*len(proof.requests[0].labels)or any(not 0<=u<len(proof.groups)for u in model.actors)or not set(model.contexts)<=set(requests):return ReportRelationBatch('invalid_numeric_capsule')
    except (ValueError,TypeError,AttributeError,KeyError):return ReportRelationBatch('invalid_proof_manifest')
    reads={k:read_report_endpoint(body,proof.namespace,requests[k])for k in keys};results=[]
    for a,b in pairs:
        rr=(reads[a],reads[b]);t=perf_counter()
        issue=next((v.status for v in rr if v.status not in ('reported_endpoint_only','no_complete_group')),None)
        if issue is not None:out=CurrentReportRelation(issue,**_cost(rr))
        elif any(v.receipt.binding_sha!=bindings[k]for v,k in zip(rr,(a,b),strict=True)):out=CurrentReportRelation('stale_endpoint_receipt',**_cost(rr))
        else:
            try:records=_records(rr,proof.groups);out=_result(rr,records,proof.groups,a,b,proof.min_groups,t,model=model)
            except KeyError:out=CurrentReportRelation('actual_group_mapping_mismatch',**_cost(rr))
        results.append((a,b,out))
    return ReportRelationBatch('reported_pair_batch_only',tuple(results),**_cost(tuple(reads.values())),elapsed_ms=1000*(perf_counter()-start))

@dataclass(frozen=True)
class ReportRefresh:
    status:str
    proof:ReportAtlasProof|None=None
    changed_groups:int=0
    changed_sum_slots:int=0
    changed_raw_slots:int=0
    rescaled_coordinates:int=0
    rescaled_sum_slots:int=0
    hkb_calls:int=0
    event_checks:int=0
    raw_source_reads:int=0
    frame_bytes:int=0
    raw_source_bytes:int=0
    elapsed_ms:float=0.
    execution_permitted:bool=field(default=False,init=False)

def refresh_current_report_endpoint(body,proof,context,old_read):
    """Value-only numeric refresh of one explicit context. Old actual report
    is supplied by caller, verified against old snapshot; not a current fact.
    No reading unrelated contexts, no currentness claim about them. Pair
    usage still requalifies actual current endpoint reports."""
    start=perf_counter();status,ctx=_proof_numeric(body,proof)
    if status!='ready':return ReportRefresh(status)
    requests,receipts,model=ctx
    if type(context)is not str or context not in requests or type(old_read)is not ReportRead or old_read.status!='reported_endpoint_only' or old_read.receipt!=receipts[context]:return ReportRefresh('explicit_old_report_required')
    old_groups={g.group:g for g in old_read.receipt.groups if g.status=='admitted_report'}
    if len(old_read.values)!=len(old_groups)or {v[0]for v in old_read.values}!=set(old_groups):return ReportRefresh('old_report_group_mismatch')
    try:
        for group,x,binding in old_read.values:
            g=old_groups[group]
            if g.binding_sha!=binding or g.coordinate_sha!=sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest():return ReportRefresh('old_report_coordinate_mismatch')
        old_records=_records((old_read,),proof.groups)
        if any(model.evidence.get((v.actor,v.context))!=(v.source_sha,v.target_sha,v.binding_sha)for v in old_records):return ReportRefresh('old_report_capsule_mismatch')
    except (ValueError,TypeError,KeyError):return ReportRefresh('invalid_old_report')
    current=read_report_endpoint(body,proof.namespace,requests[context]);cost=_cost((current,))
    if current.status!='reported_endpoint_only':return ReportRefresh(current.status,**cost,elapsed_ms=1000*(perf_counter()-start))
    if {g.group for g in current.receipt.groups}!={g.group for g in old_read.receipt.groups}or {v[0]for v in current.values}!=set(old_groups):return ReportRefresh('availability_or_group_scope_changed',**cost,elapsed_ms=1000*(perf_counter()-start))
    try:new_records=_records((current,),proof.groups)
    except KeyError:return ReportRefresh('actual_group_mapping_mismatch',**cost)
    old_by={(v.actor,v.context):v for v in old_records};new_by={(v.actor,v.context):v for v in new_records}
    if set(old_by)!=set(new_by):return ReportRefresh('availability_or_group_scope_changed',**cost)
    changed=0;slots=rawslots=rescale=rescale_slots=0
    for k in sorted(old_by):
        old,new=old_by[k],new_by[k]
        if old.binding_sha==new.binding_sha:continue
        d=model.revise_value(old,new);changed+=1;slots+=d['changed_sum_slots'];rawslots+=d['changed_raw_slots'];rescale+=d['rescaled_coordinates'];rescale_slots+=d['rescaled_sum_slots']
    cap=pack_numeric_atlas(model);from dataclasses import replace
    draft=replace(proof,endpoint_receipts=tuple(current.receipt if v.context==context else v for v in proof.endpoint_receipts),capsule=cap.wire,capsule_sha=cap.sha,manifest_sha='')
    updated=replace(draft,manifest_sha=sha256(proof_manifest(draft)).hexdigest())
    return ReportRefresh('reported_local_numeric_refresh_only',updated,changed,slots,rawslots,rescale,rescale_slots,**cost,elapsed_ms=1000*(perf_counter()-start))

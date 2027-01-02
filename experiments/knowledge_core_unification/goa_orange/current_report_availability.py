"""Atomic current HKB reported endpoint availability/group migration.

Numerical historical operands only, never current source authority. Stable
actual-group ID mapping, no global graph or inferred per-witness coordinate.
"""
from dataclasses import dataclass,field,asdict,replace
from hashlib import sha256
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,encode,name
from .current_report_relation_atlas import (ReportEndpointRequest,EndpointReportReceipt,ReportRead,CurrentReportRelation,ReportRelationBatch,
    read_report_endpoint,_scope,_records,_cost,_result,_pairs)
from .factorized_relation_atlas import ObservedEndpoint,HybridMaskedAtlas,ExemplarAtlas,_binding
from .relation_availability import MutableDenseRelationAtlas,migrate_numeric,choose_migration_storage,retained_exemplars
from .relation_atlas_wire import pack_numeric_atlas,restore_numeric_atlas

VALID=('reported_endpoint_only','no_complete_group','endpoint_unavailable')
KINDS={HybridMaskedAtlas:'hybrid',MutableDenseRelationAtlas:'dense',ExemplarAtlas:'exemplar'}

@dataclass(frozen=True)
class AvailabilityReportProof:
    namespace:str
    requests:tuple[ReportEndpointRequest,...]
    endpoint_receipts:tuple[EndpointReportReceipt,...]
    groups:tuple[str,...] # stable append-only mapping, retired names retained
    min_groups:int
    storage_kind:str
    capsule:bytes
    capsule_sha:str
    manifest_sha:str
    execution_permitted:bool=field(default=False,init=False)

def availability_manifest(proof):
    return encode(dict(version='goa.report-availability.v1',namespace=proof.namespace,min_groups=proof.min_groups,requests=tuple(dict(context=v.context,packet=Query.parse(v.packet).wire().hex(),event=v.event,target_identity=v.target_identity,labels=v.labels)for v in proof.requests),endpoint_receipts=tuple(asdict(v)for v in proof.endpoint_receipts),stable_actual_groups=proof.groups,storage_kind=proof.storage_kind,capsule_sha=proof.capsule_sha))

def _new_proof(namespace,requests,receipts,groups,min_groups,model):
    cap=pack_numeric_atlas(model);draft=AvailabilityReportProof(namespace,requests,receipts,groups,min_groups,KINDS[type(model)],cap.wire,cap.sha,'')
    return replace(draft,manifest_sha=sha256(availability_manifest(draft)).hexdigest())

def _group_mapping(existing,receipts):
    if type(existing)is not tuple or len(set(existing))!=len(existing)or any(type(v)is not str or not v for v in existing):raise ValueError('explicit stable actual group mapping')
    for v in existing:name(v)
    current={g.group for r in receipts for g in r.groups};out=(*existing,*sorted(current-set(existing)))
    if len(out)>4096:raise ValueError('stable group mapping budget')
    return out

@dataclass(frozen=True)
class AvailabilityBuild:
    status:str
    proof:AvailabilityReportProof|None=None
    storage_candidates:tuple=()
    model_bytes:int=0
    capsule_bytes:int=0
    manifest_bytes:int=0
    hkb_calls:int=0
    event_checks:int=0
    raw_source_reads:int=0
    frame_bytes:int=0
    raw_source_bytes:int=0
    elapsed_ms:float=0.
    retained_operands:tuple=()
    retained_operand_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)

def build_available_report_atlas(body,namespace,requests,*,min_groups=2,stable_groups=(),adaptive=True,retain_groups=()):
    start=perf_counter()
    if type(body)is not KnowledgeBody or body._owner.namespace!=namespace:return AvailabilityBuild('foreign_namespace')
    if type(min_groups)is not int or not body._minimum<=min_groups<=64 or type(adaptive)is not bool or type(retain_groups)is not tuple or any(type(v)is not str for v in retain_groups):raise ValueError('explicit actual group minimum/storage/retention')
    try:_scope(requests)
    except (ValueError,TypeError):return AvailabilityBuild('incompatible_endpoint_inventory')
    reads=[]
    for req in requests:
        r=read_report_endpoint(body,namespace,req,allow_unavailable=True);reads.append(r)
        if r.status not in VALID:return AvailabilityBuild(r.status,**_cost(reads))
    receipts=tuple(r.receipt for r in reads)
    try:groups=_group_mapping(stable_groups,receipts);records=_records(reads,groups)
    except (ValueError,KeyError):return AvailabilityBuild('group_mapping_refused',**_cost(reads))
    if len({v.context for v in records})<2:return AvailabilityBuild('insufficient_complete_endpoints',**_cost(reads))
    try:
        h=HybridMaskedAtlas(records,min_groups);choice=choose_migration_storage(h,known_records=records)if adaptive else None;model=choice.model if choice else h;proof=_new_proof(namespace,requests,receipts,groups,min_groups,model)
    except (ValueError,ArithmeticError):return AvailabilityBuild('numeric_storage_refused',**_cost(reads))
    retained=tuple(v for v in records if groups[v.actor]in retain_groups)
    return AvailabilityBuild('reported_availability_atlas_only',proof,choice.candidates if choice else(('hybrid',h.model_bytes),),model.model_bytes,len(proof.capsule),len(availability_manifest(proof)),**_cost(reads),elapsed_ms=1000*(perf_counter()-start),retained_operands=retained,retained_operand_bytes=_operand_bytes(retained))

def _validate(body,proof):
    if type(body)is not KnowledgeBody or type(proof)is not AvailabilityReportProof or body._owner.namespace!=proof.namespace:return 'foreign_or_invalid_proof',None
    if type(proof.min_groups)is not int or not body._minimum<=proof.min_groups<=64:return 'invalid_group_policy',None
    try:
        _scope(proof.requests);requests={v.context:v for v in proof.requests};receipts={v.context:v for v in proof.endpoint_receipts}
        if len(proof.endpoint_receipts)!=len(requests)or set(receipts)!=set(requests)or len(set(proof.groups))!=len(proof.groups)or len(proof.groups)>4096 or sha256(availability_manifest(proof)).hexdigest()!=proof.manifest_sha:return 'invalid_availability_manifest',None
        for g in proof.groups:name(g)
        current={g.group for r in proof.endpoint_receipts for g in r.groups}
        if not current<=set(proof.groups):return 'invalid_stable_group_mapping',None
        model=restore_numeric_atlas(proof.capsule,proof.capsule_sha)
        if type(model)not in KINDS or KINDS[type(model)]!=proof.storage_kind or model.min_groups!=proof.min_groups or model.d!=2*len(proof.requests[0].labels):return 'invalid_numeric_capsule',None
        gi={g:i for i,g in enumerate(proof.groups)};expected={(gi[g.group],r.context):(g.binding_sha,g.binding_sha)for r in proof.endpoint_receipts for g in r.groups if g.status=='admitted_report'}
        if set(model.evidence)!=set(expected)or any(model.evidence[k][:2]!=v for k,v in expected.items()):return 'invalid_capsule_inventory',None
    except (ValueError,TypeError,AttributeError,KeyError):return 'invalid_availability_manifest',None
    return 'ready',(requests,receipts,model)

def project_available_report_relations(body,proof,pairs):
    start=perf_counter();status,ctx=_validate(body,proof)
    if status!='ready':return ReportRelationBatch(status)
    requests,receipts,model=ctx
    try:keys=_pairs(pairs,requests)
    except ValueError:return ReportRelationBatch('invalid_pair_inventory')
    reads={k:read_report_endpoint(body,proof.namespace,requests[k],allow_unavailable=True)for k in keys};results=[]
    for a,b in pairs:
        rr=(reads[a],reads[b]);t=perf_counter();issue=next((v.status for v in rr if v.status not in VALID),None)
        if issue is not None:out=CurrentReportRelation(issue,**_cost(rr))
        elif any(v.receipt!=receipts[k]for v,k in zip(rr,(a,b),strict=True)):out=CurrentReportRelation('stale_endpoint_receipt',**_cost(rr))
        else:
            try:out=_result(rr,_records(rr,proof.groups),proof.groups,a,b,proof.min_groups,t,model=model)
            except KeyError:out=CurrentReportRelation('actual_group_mapping_mismatch',**_cost(rr))
        results.append((a,b,out))
    return ReportRelationBatch('reported_pair_batch_only',tuple(results),**_cost(tuple(reads.values())),elapsed_ms=1000*(perf_counter()-start))

def direct_available_report_relations(body,namespace,requests,pairs,*,min_groups=2):
    start=perf_counter()
    if type(body)is not KnowledgeBody or body._owner.namespace!=namespace:return ReportRelationBatch('foreign_namespace')
    if type(min_groups)is not int or not body._minimum<=min_groups<=64:raise ValueError('actual HKB group minimum')
    try:_scope(requests);by={v.context:v for v in requests};keys=_pairs(pairs,by)
    except (ValueError,TypeError):return ReportRelationBatch('incompatible_endpoint_inventory')
    reads={k:read_report_endpoint(body,namespace,by[k],allow_unavailable=True)for k in keys};results=[]
    for a,b in pairs:
        rr=(reads[a],reads[b]);t=perf_counter();issue=next((v.status for v in rr if v.status not in VALID),None)
        if issue is not None:out=CurrentReportRelation(issue,**_cost(rr))
        else:
            groups=tuple(sorted({g.group for v in rr for g in v.receipt.groups}));out=_result(rr,_records(rr,groups),groups,a,b,min_groups,t)
        results.append((a,b,out))
    return ReportRelationBatch('reported_pair_batch_only',tuple(results),**_cost(tuple(reads.values())),elapsed_ms=1000*(perf_counter()-start))

def _operand_bytes(operands):
    return sum(4+len(v.context.encode())+96+len(v.coordinate)*8 for v in operands)

def _verified_old_operand(v,proof,model,receipts):
    if type(v)is not ObservedEndpoint or v.binding_sha!=_binding(v)or not 0<=v.actor<len(proof.groups)or v.context not in receipts or model.evidence.get((v.actor,v.context))!=(v.source_sha,v.target_sha,v.binding_sha):raise ValueError('exact historical endpoint operand')
    g=next((q for q in receipts[v.context].groups if q.group==proof.groups[v.actor] and q.status=='admitted_report'),None)
    if g is None or g.binding_sha!=v.source_sha or g.binding_sha!=v.target_sha or g.coordinate_sha!=sha256(np.asarray(v.coordinate,dtype='<f8').tobytes()).hexdigest():raise ValueError('historical reported group binding')

def retain_report_operands(proof,reads,*,groups=None):
    """Explicit exact old numerical operands from prior report reads.
    No historical source scan and no source authority."""
    if type(proof)is not AvailabilityReportProof or sha256(availability_manifest(proof)).hexdigest()!=proof.manifest_sha:raise ValueError('explicit availability snapshot')
    if type(reads)is not tuple or groups is not None and type(groups)is not tuple:raise ValueError('explicit report operands')
    model=restore_numeric_atlas(proof.capsule,proof.capsule_sha);receipts={r.context:r for r in proof.endpoint_receipts};out={}
    for read in reads:
        if type(read)is not ReportRead or read.status not in VALID or read.receipt is None or receipts.get(read.receipt.context)!=read.receipt:raise ValueError('historical endpoint receipt mismatch')
        for v in _records((read,),proof.groups):
            if groups is not None and proof.groups[v.actor]not in groups:continue
            _verified_old_operand(v,proof,model,receipts);out[v.actor,v.context]=v
    return tuple(out[k]for k in sorted(out))

@dataclass(frozen=True)
class AvailabilityMigration:
    status:str
    proof:AvailabilityReportProof|None=None
    old_storage:str|None=None
    new_storage:str|None=None
    storage_candidates:tuple=()
    unavailable_storage:tuple=()
    migrating_groups:int=0
    added_groups:int=0
    removed_groups:int=0
    value_changed_groups:int=0
    retained_operand_bytes:int=0
    acquired_old_contexts:int=0
    raw_exemplar_operands:int=0
    changed_classes:int=0
    changed_pair_slots:int=0
    rescaled_coordinates:int=0
    model_bytes:int=0
    capsule_bytes:int=0
    manifest_bytes:int=0
    hkb_calls:int=0
    event_checks:int=0
    raw_source_reads:int=0
    frame_bytes:int=0
    raw_source_bytes:int=0
    elapsed_ms:float=0.
    value_update_slots:int=0
    removed_operand_endpoints:int=0
    added_operand_endpoints:int=0
    actors_added:int=0
    actors_removed:int=0
    contexts_added:int=0
    contexts_removed:int=0
    raw_to_sum:int=0
    sum_to_raw:int=0
    rescaled_sum_slots:int=0
    execution_permitted:bool=field(default=False,init=False)

def migrate_current_report_availability(body,proof,context,*,old_operands=(),max_context_reads=16,adaptive=True):
    """Detached atomic availability patch. Old operands are numerical
    history only; unchanged-context reads must exactly match old snapshot."""
    start=perf_counter();status,ctx=_validate(body,proof)
    if status!='ready':return AvailabilityMigration(status)
    requests,receipts,model=ctx
    if type(context)is not str or context not in requests or type(old_operands)is not tuple or type(max_context_reads)is not int or not 1<=max_context_reads<=64 or type(adaptive)is not bool:return AvailabilityMigration('invalid_migration_policy')
    historical={};rawkeys=set()
    try:
        for v in old_operands:
            _verified_old_operand(v,proof,model,receipts)
            if (v.actor,v.context)in historical:raise ValueError('duplicate old operand')
            historical[v.actor,v.context]=v
        for v in retained_exemplars(model):
            _verified_old_operand(v,proof,model,receipts);k=(v.actor,v.context)
            if k not in historical:historical[k]=v;rawkeys.add(k)
    except (ValueError,TypeError,KeyError):return AvailabilityMigration('invalid_historical_operand')
    reads={context:read_report_endpoint(body,proof.namespace,requests[context],allow_unavailable=True)}
    def fail(status):
        return AvailabilityMigration(status,old_storage=proof.storage_kind,retained_operand_bytes=_operand_bytes(old_operands),acquired_old_contexts=len(reads)-1,**_cost(tuple(reads.values())),elapsed_ms=1000*(perf_counter()-start))
    current=reads[context]
    if current.status not in VALID:return fail(current.status)
    old_receipt=receipts[context];new_receipts=tuple(current.receipt if v.context==context else v for v in proof.endpoint_receipts)
    try:groups=_group_mapping(proof.groups,new_receipts)
    except ValueError:return fail('group_mapping_refused')
    old_by={g.group:g for g in old_receipt.groups if g.status=='admitted_report'};new_by={g.group:g for g in current.receipt.groups if g.status=='admitted_report'}
    migrating=set(old_by)^set(new_by);common_changed={g for g in set(old_by)&set(new_by)if old_by[g].binding_sha!=new_by[g].binding_sha};gi={g:i for i,g in enumerate(groups)}
    actors={gi[g]for g in migrating};required={k for k in model.evidence if k[0]in actors}|{(gi[g],context)for g in common_changed}
    for k in sorted(required):
        if k in historical:continue
        u,c=k
        if c==context:return fail('old_changed_context_operand_required')
        if c not in reads:
            if len(reads)>=max_context_reads:return fail('affected_context_read_budget_refused')
            reads[c]=read_report_endpoint(body,proof.namespace,requests[c],allow_unavailable=True)
        rr=reads[c]
        if rr.status not in VALID or rr.receipt!=receipts[c]:return fail('historical_operand_unavailable')
        try:
            for v in _records((rr,),proof.groups):
                _verified_old_operand(v,proof,model,receipts);historical[v.actor,v.context]=v
        except (ValueError,KeyError):return fail('invalid_historical_operand')
        if k not in historical:return fail('historical_operand_unavailable')
    current_records={(v.actor,v.context):v for v in _records((current,),groups)}
    # All mutations on a detached numerical capsule. Original proof remains
    # untouched even if any later verification or storage bound fails.
    val_slots=val_rescale=0
    try:
        for g in sorted(common_changed):
            k=(gi[g],context);d=model.revise_value(historical[k],current_records[k]);val_slots+=d.get('changed_sum_slots',0);val_rescale+=d.get('rescaled_coordinates',0)
        stats=None
        if actors:
            old=tuple(historical[k]for k in sorted(model.evidence)if k[0]in actors);new=tuple(v for k,v in sorted(historical.items())if k in model.evidence and k[0]in actors and k[1]!=context)+tuple(v for k,v in sorted(current_records.items())if k[0]in actors)
            # Known unchanged exact operands plus actual changed context.
            prospective={k:v for k,v in model.evidence.items()if k[0]not in actors};prospective.update({(v.actor,v.context):(v.source_sha,v.target_sha,v.binding_sha)for v in new})
            known={k:v for k,v in historical.items()if prospective.get(k)==(v.source_sha,v.target_sha,v.binding_sha)};known.update({k:v for k,v in current_records.items()if prospective.get(k)==(v.source_sha,v.target_sha,v.binding_sha)})
            model,stats=migrate_numeric(model,old,new,known_records=tuple(known.values()))
        else:known={k:v for k,v in historical.items()if model.evidence.get(k)==(v.source_sha,v.target_sha,v.binding_sha)};known.update(current_records)
        if len(model.contexts)<2:return fail('insufficient_complete_endpoints')
        choice=choose_migration_storage(model,known_records=tuple(known.values()))if adaptive else None
        if choice:model=choice.model
        updated=_new_proof(proof.namespace,proof.requests,new_receipts,groups,proof.min_groups,model)
        # Revalidate new capsule's explicit inventory (no reads/current claim).
        st,_=_validate(body,updated)
        if st!='ready':return fail('patched_inventory_mismatch')
    except (ValueError,ArithmeticError,KeyError):return fail('numeric_migration_refused')
    return AvailabilityMigration('reported_availability_patch_only',updated,proof.storage_kind,updated.storage_kind,choice.candidates if choice else((updated.storage_kind,model.model_bytes),),choice.unavailable if choice else(),len(migrating),len(set(new_by)-set(old_by)),len(set(old_by)-set(new_by)),len(common_changed),_operand_bytes(old_operands),len(reads)-1,len(rawkeys&required),stats.changed_classes if stats else 0,(stats.changed_pair_slots if stats else 0),val_rescale+(stats.rescaled_coordinates if stats else 0),model.model_bytes,len(updated.capsule),len(availability_manifest(updated)),**_cost(tuple(reads.values())),elapsed_ms=1000*(perf_counter()-start),value_update_slots=val_slots,removed_operand_endpoints=stats.removed_endpoints if stats else 0,added_operand_endpoints=stats.added_endpoints if stats else 0,actors_added=stats.actors_added if stats else 0,actors_removed=stats.actors_removed if stats else 0,contexts_added=stats.contexts_added if stats else 0,contexts_removed=stats.contexts_removed if stats else 0,raw_to_sum=stats.raw_to_sum if stats else 0,sum_to_raw=stats.sum_to_raw if stats else 0,rescaled_sum_slots=stats.rescaled_sum_slots if stats else 0)

@dataclass(frozen=True)
class CompactAvailabilityProof:
    namespace:str
    requests:tuple[ReportEndpointRequest,...]
    endpoint_bindings:tuple[tuple[str,str],...]
    groups:tuple[str,...]
    min_groups:int
    storage_kind:str
    capsule:bytes
    capsule_sha:str
    manifest_sha:str
    execution_permitted:bool=field(default=False,init=False)

def compact_availability_manifest(proof):
    return encode(dict(version='goa.compact-report-availability.v1',namespace=proof.namespace,min_groups=proof.min_groups,requests=tuple(dict(context=v.context,packet=Query.parse(v.packet).wire().hex(),event=v.event,target_identity=v.target_identity,labels=v.labels)for v in proof.requests),endpoint_bindings=proof.endpoint_bindings,stable_actual_groups=proof.groups,storage_kind=proof.storage_kind,capsule_sha=proof.capsule_sha))

def compact_availability_proof(proof):
    if type(proof)is not AvailabilityReportProof or sha256(availability_manifest(proof)).hexdigest()!=proof.manifest_sha:raise ValueError('explicit full numeric availability snapshot')
    m=restore_numeric_atlas(proof.capsule,proof.capsule_sha)
    if type(m)not in KINDS or KINDS[type(m)]!=proof.storage_kind:raise ValueError('storage-kind mismatch')
    p=CompactAvailabilityProof(proof.namespace,proof.requests,tuple((r.context,r.binding_sha)for r in proof.endpoint_receipts),proof.groups,proof.min_groups,proof.storage_kind,proof.capsule,proof.capsule_sha,'')
    return replace(p,manifest_sha=sha256(compact_availability_manifest(p)).hexdigest())

def project_compact_available_report_relations(body,proof,pairs):
    """Same full current raw-report checks; no historical migration operands
    retained in compact manifest, so migration requires explicit full proof."""
    start=perf_counter()
    if type(body)is not KnowledgeBody or type(proof)is not CompactAvailabilityProof or body._owner.namespace!=proof.namespace:return ReportRelationBatch('foreign_or_invalid_proof')
    if type(proof.min_groups)is not int or not body._minimum<=proof.min_groups<=64:return ReportRelationBatch('invalid_group_policy')
    try:
        _scope(proof.requests);requests={v.context:v for v in proof.requests};bindings=dict(proof.endpoint_bindings);keys=_pairs(pairs,requests)
        for g in proof.groups:name(g)
        if len(set(proof.groups))!=len(proof.groups)or len(proof.groups)>4096 or len(proof.endpoint_bindings)!=len(requests)or set(bindings)!=set(requests)or sha256(compact_availability_manifest(proof)).hexdigest()!=proof.manifest_sha:return ReportRelationBatch('invalid_availability_manifest')
        model=restore_numeric_atlas(proof.capsule,proof.capsule_sha)
        if type(model)not in KINDS or KINDS[type(model)]!=proof.storage_kind or model.min_groups!=proof.min_groups or model.d!=2*len(proof.requests[0].labels)or any(not 0<=u<len(proof.groups)for u in model.actors)or not set(model.contexts)<=set(requests):return ReportRelationBatch('invalid_numeric_capsule')
    except (ValueError,TypeError,AttributeError,KeyError):return ReportRelationBatch('invalid_availability_manifest')
    reads={k:read_report_endpoint(body,proof.namespace,requests[k],allow_unavailable=True)for k in keys};results=[]
    for a,b in pairs:
        rr=(reads[a],reads[b]);t=perf_counter();issue=next((v.status for v in rr if v.status not in VALID),None)
        if issue is not None:out=CurrentReportRelation(issue,**_cost(rr))
        elif any(v.receipt.binding_sha!=bindings[k]for v,k in zip(rr,(a,b),strict=True)):out=CurrentReportRelation('stale_endpoint_receipt',**_cost(rr))
        else:
            try:out=_result(rr,_records(rr,proof.groups),proof.groups,a,b,proof.min_groups,t,model=model)
            except KeyError:out=CurrentReportRelation('actual_group_mapping_mismatch',**_cost(rr))
        results.append((a,b,out))
    return ReportRelationBatch('reported_pair_batch_only',tuple(results),**_cost(tuple(reads.values())),elapsed_ms=1000*(perf_counter()-start))

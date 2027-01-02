"""Atomic multi-context numeric patch of explicitly reported HKB endpoints.

Historical operands authorize no current read. Changed receipts are deduplicated
and all required old operands established before a detached patch is attempted.
"""
from dataclasses import dataclass,field
from time import perf_counter
from .current_report_availability import (
    VALID, AvailabilityReportProof, _validate, _verified_old_operand,
    _operand_bytes, _group_mapping, _new_proof, availability_manifest,
)
from .current_report_relation_atlas import read_report_endpoint,_records,_cost
from .relation_availability import retained_exemplars,migrate_numeric,choose_migration_storage

@dataclass(frozen=True)
class BatchMigration:
    status:str
    proof:AvailabilityReportProof|None=None
    changed_contexts:tuple=()
    affected_actors:int=0
    availability_actors:int=0
    value_only_endpoints:int=0
    retained_operand_bytes:int=0
    acquired_old_contexts:int=0
    raw_exemplar_operands:int=0
    model_bytes:int=0
    capsule_bytes:int=0
    manifest_bytes:int=0
    old_storage:str|None=None
    new_storage:str|None=None
    hkb_calls:int=0
    event_checks:int=0
    raw_source_reads:int=0
    frame_bytes:int=0
    raw_source_bytes:int=0
    elapsed_ms:float=0.
    execution_permitted:bool=field(default=False,init=False)

def migrate_current_report_batch(body,proof,contexts,*,old_operands=(),max_context_reads=16,adaptive=True):
    start=perf_counter();status,ctx=_validate(body,proof)
    if status!='ready':return BatchMigration(status)
    req,old_receipts,model=ctx
    if (type(contexts)is not tuple or not contexts or any(type(c)is not str or c not in req for c in contexts)
        or len(set(contexts))!=len(contexts) or type(old_operands)is not tuple or type(max_context_reads)is not int
        or not len(contexts)<=max_context_reads<=64 or type(adaptive)is not bool):
        return BatchMigration('invalid_batch_policy')
    contexts=tuple(sorted(contexts));changed=set(contexts);reads={};historical={};rawkeys=set()
    journal=len(body._journal)
    def report(status,**kwargs):
        return BatchMigration(status,changed_contexts=contexts,old_storage=proof.storage_kind,
            retained_operand_bytes=_operand_bytes(old_operands),acquired_old_contexts=len(set(reads)-changed),
            **_cost(tuple(reads.values())),elapsed_ms=(perf_counter()-start)*1000,**kwargs)
    try:
        for v in old_operands:
            _verified_old_operand(v,proof,model,old_receipts);k=(v.actor,v.context)
            if k in historical:raise ValueError('duplicate old operand')
            historical[k]=v
        for v in retained_exemplars(model):
            _verified_old_operand(v,proof,model,old_receipts);k=(v.actor,v.context)
            if k not in historical:historical[k]=v;rawkeys.add(k)
    except (ValueError,TypeError,KeyError,AttributeError):return BatchMigration('invalid_historical_operand')
    # Read each named context exactly once. No patch on a true event identity
    # or within-group value conflict; cross-group disagreement remains reported.
    for c in contexts:
        r=read_report_endpoint(body,proof.namespace,req[c],allow_unavailable=True);reads[c]=r
        if r.status not in VALID:return report(r.status)
        if any(g.status=='within_group_value_conflict'for g in r.receipt.groups):
            return report('within_group_conflict_batch_refused')
    new_receipts=tuple(reads[r.context].receipt if r.context in changed else r for r in proof.endpoint_receipts)
    try:groups=_group_mapping(proof.groups,new_receipts)
    except ValueError:return report('group_mapping_refused')
    gi={g:i for i,g in enumerate(groups)};availability=set();value=set()
    for c in contexts:
        old={g.group:g.binding_sha for g in old_receipts[c].groups if g.status=='admitted_report'}
        new={g.group:g.binding_sha for g in reads[c].receipt.groups if g.status=='admitted_report'}
        availability.update(gi[g]for g in set(old)^set(new))
        value.update((gi[g],c)for g in set(old)&set(new)if old[g]!=new[g])
    required={k for k in model.evidence if k[0]in availability}|value
    current={(v.actor,v.context):v for v in _records(tuple(reads[c]for c in contexts),groups)}
    for k in sorted(required):
        if k in historical:continue
        u,c=k
        # A current changed receipt can still contain an exact unchanged
        # individual report, even though its whole endpoint digest changed.
        if c in changed:
            v=current.get(k)
            if v is not None:
                try:_verified_old_operand(v,proof,model,old_receipts);historical[k]=v
                except (ValueError,KeyError):pass
            if k not in historical:return report('old_changed_context_operand_required')
            continue
        if c not in reads:
            if len(reads)>=max_context_reads:return report('affected_context_read_budget_refused')
            reads[c]=read_report_endpoint(body,proof.namespace,req[c],allow_unavailable=True)
        rr=reads[c]
        if rr.status not in VALID or rr.receipt!=old_receipts[c]:return report('historical_operand_unavailable')
        try:
            for v in _records((rr,),proof.groups):
                _verified_old_operand(v,proof,model,old_receipts);historical[v.actor,v.context]=v
        except (ValueError,KeyError):return report('invalid_historical_operand')
        if k not in historical:return report('historical_operand_unavailable')
    # Availability migration subsumes every value update for the same actor,
    # including simultaneous updates in multiple contexts.
    value_only={k for k in value if k[0]not in availability}
    try:
        for k in sorted(value_only):model.revise_value(historical[k],current[k])
        if availability:
            old=tuple(historical[k]for k in sorted(model.evidence)if k[0]in availability)
            new=tuple(v for k,v in sorted(historical.items())if k in model.evidence and k[0]in availability and k[1]not in changed)+tuple(v for k,v in sorted(current.items())if k[0]in availability)
            ev={k:v for k,v in model.evidence.items()if k[0]not in availability};ev.update({(v.actor,v.context):(v.source_sha,v.target_sha,v.binding_sha)for v in new})
            known={k:v for k,v in historical.items()if ev.get(k)==(v.source_sha,v.target_sha,v.binding_sha)}
            known.update({k:v for k,v in current.items()if ev.get(k)==(v.source_sha,v.target_sha,v.binding_sha)})
            model,_=migrate_numeric(model,old,new,known_records=tuple(known.values()))
        else:
            known={k:v for k,v in historical.items()if model.evidence.get(k)==(v.source_sha,v.target_sha,v.binding_sha)}
            known.update(current)
        if len(model.contexts)<2:return report('insufficient_complete_endpoints')
        if adaptive:model=choose_migration_storage(model,known_records=tuple(known.values())).model
        updated=_new_proof(proof.namespace,proof.requests,new_receipts,groups,proof.min_groups,model)
        st,_=_validate(body,updated)
        if st!='ready':return report('patched_inventory_mismatch')
    except (ValueError,ArithmeticError,KeyError):return report('numeric_migration_refused')
    if len(body._journal)!=journal:return report('group_or_owner_changed')
    return report('reported_batch_patch_only',proof=updated,affected_actors=len(availability|{k[0]for k in value}),
        availability_actors=len(availability),value_only_endpoints=len(value_only),raw_exemplar_operands=len(rawkeys&required),
        model_bytes=model.model_bytes,capsule_bytes=len(updated.capsule),manifest_bytes=len(availability_manifest(updated)),
        new_storage=updated.storage_kind)

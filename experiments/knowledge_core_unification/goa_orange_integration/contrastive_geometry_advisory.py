"""Readout-neutral versioned task orientation advisory from actual current HKB."""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.contract import Query,encode
from .geometry_advisory import _proof
from .current_contrastive_atlas import ContrastiveAtlasProof,rank_current_contrastive
from .current_contrastive_set import CurrentSetProof,project_current_contrastive_set

@dataclass(frozen=True)
class ContrastiveGeometryAdvisory:
    status:str
    wire:bytes
    external_geometry_only:bool=field(default=True,init=False)
    native_c_fingerprint:None=field(default=None,init=False)
    native_zap_pin:None=field(default=None,init=False)
    native_role_lease:None=field(default=None,init=False)
    physical_resonance_tick:None=field(default=None,init=False)
    source_authenticated:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def _declared(model,residual,query,candidates,*,_memo=None):
    rows=[];seen={}
    def ref(spec,r):
        # Optional call-local exact raw metadata cache, not source evidence.
        # The canonical per-plan order and actual HKB reissue are unchanged.
        cachekey=(spec.key,spec.scope,spec.context,spec.time,spec.labels,r.packet,r.anchor,r.identity)if _memo is not None else None
        cached=_memo.get(cachekey)if _memo is not None else None
        if cached is None:
            q=Query.parse(r.packet);wire=q.wire();sh=sha256(wire).hexdigest();o=q.orientations[0]
            key=(spec.key,spec.scope,spec.context,spec.time,spec.labels,sh,r.anchor,r.identity)
            if _memo is None and key in seen:return seen[key]
            row=dict(chart=spec.key,labels=spec.labels,query=sh,scope=q.scope,context=q.context,time=q.time,
                predicate=o.predicate,from_role=o.from_role,to_role=o.to_role,identity=o.identity,expected_anchor=r.anchor,expected_identity=r.identity,
                external_hkb_cue64_sha=sha256(encode(q.cue64)).hexdigest(),cue_kind='external_hkb64_not_native_c',provenance=q.provenance)
            if _memo is not None:
                if len(_memo)>=8192:raise ValueError('bounded call-local declaration metadata cache')
                _memo[cachekey]=(key,row)
        else:key,row=cached
        if key not in seen:
            seen[key]=len(rows);rows.append(row)
        return seen[key]
    def pairs(v):return tuple((ref(model.specs[0],p.left),ref(model.specs[1],p.right),p.group)for p in v)
    fit=pairs(model.fit);select=pairs(model.select);cal=pairs(residual);held=(ref(model.specs[0],query),tuple(ref(model.specs[1],p)for p in candidates))
    return tuple(rows),dict(fit=fit,selection=select,residual=cal,held=held)

def issue_contrastive_advisory(body,*,proof,query,candidates,query_group=None,max_reads=4096,engine='legacy'):
    if type(proof)is ContrastiveAtlasProof:
        if query_group is not None or engine!='legacy':raise ValueError('raw rank advisory does not assert residual group or calibrated engine')
        model=proof;residual=()
        result=rank_current_contrastive(body,proof=model,query=query,candidates=candidates,max_reads=max_reads)
        ranked=result
        # These exact statuses indicate that the support proof requalified.
        valid=result.status in ('numeric_ranking_only','partial_numeric_ranking_only','unqualified_query','query_witness_group_overlap')
        cal_valid=False;selected=None
    elif type(proof)is CurrentSetProof:
        model=proof.orientation;residual=proof.residual
        result=project_current_contrastive_set(body,proof=proof,query=query,candidates=candidates,query_group=query_group,max_reads=max_reads,engine=engine)
        ranked=result.ranking
        # Only a successfully reissued calibration may be represented as current.
        valid=result.proof_sha==proof.binding_sha and result.status in ('candidate_set_only','insufficient_groups_full_set')
        cal_valid=valid;selected=result.candidates if valid else None
    else:raise ValueError('declared current contrastive proof type')
    declared,refs=_declared(model,residual,query,candidates)
    table={}
    def source_ref(s):
        v=_proof(s)
        if v is None:return None
        k=encode(v)
        if k not in table:table[k]=(len(table),v)
        return table[k][0]
    support=tuple((source_ref(p),source_ref(q))for l,r,p,q in model.support)if valid else ()
    cal=None
    if cal_valid:
        indexes=tuple(source_ref(p)for p in proof.residual_evidence)
        cal=dict(binding=proof.binding_sha,risk=proof.calibration.risk,mode=proof.calibration.mode,threshold=proof.calibration.threshold,
                 group_count=len(proof.calibration.groups),rank=proof.calibration.order_rank,residual_bindings=proof.residual_bindings,
                 residual_source_refs=tuple(tuple(indexes[i]for i in rr)for rr in proof.residual_evidence_refs),selected=selected,exchangeability_verified=False)
    summary=None
    if ranked is not None and (valid or type(proof)is ContrastiveAtlasProof):
        summary=dict(status=ranked.status,query_source=source_ref(ranked.query),rows=tuple(dict(anchor=r.anchor,identity=r.identity,status=r.status,distance=r.distance,source=source_ref(r.source))for r in ranked.rows),
                 numeric_order=ranked.numeric_order,identity_matches=ranked.identity_matches,binding=ranked.binding_sha,factual_match_verified=False)
    doc=dict(version='goa.contrastive-advisory.v1',namespace=model.namespace,status=result.status,query_group=query_group,projection_binding=result.binding_sha,declared_queries=declared,declared_plan_refs=refs,
            model=dict(binding=model.binding_sha,mode=model.mode,bytes=model.model.model_bytes,selected_reg=model.model.regularization,
                selection_mrr=model.selection_mrr,converged=model.model.converged,support_refs=support)if valid else None,
            source_proofs=tuple(x[1]for x in table.values()),ranking=summary,calibration=cal,actual_source_calls=result.source_calls,actual_source_bytes=result.source_bytes,
            native=dict(status='not_admitted_cross_source_native_boundary',native_c_fingerprint=None,native_zap_pin=None,native_role_lease=None,
                physical_resonance_tick=None,source_association_verified=False,old_skill_current_positive=False),
            source_authenticated=False,execution_permitted=False)
    wire=encode(doc)
    if len(wire)>8<<20:raise ValueError('bounded contrastive geometry advisory wire')
    return ContrastiveGeometryAdvisory(result.status,wire)

def verify_contrastive_advisory(body,*,proof,query,candidates,wire,query_group=None,max_reads=4096,engine='legacy'):
    if type(wire)is not bytes or not 1<=len(wire)<=8<<20:raise ValueError('bounded contrastive advisory wire')
    now=issue_contrastive_advisory(body,proof=proof,query=query,candidates=candidates,query_group=query_group,max_reads=max_reads,engine=engine)
    return now if now.wire==wire else None

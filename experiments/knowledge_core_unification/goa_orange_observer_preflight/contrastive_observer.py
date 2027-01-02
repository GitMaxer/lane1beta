"""Readout-neutral opt-in G105 current contrastive advisory observer.

External task orientation/rank/set is independently reissued from actual
current HKB. Only after exact wire and support/role/group qualification is
actual registered stock incoming metadata inspected by the same N46 seam.
A contrastive rank is never native source association or role selection.
No receiver opening, scheduling, activation, afferent, training, or tick.
"""
from dataclasses import dataclass,field,asdict
from hashlib import sha256
from math import isfinite
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,decode,encode
from ..goa_orange_integration.contrastive_geometry_advisory import issue_contrastive_advisory
from ..goa_orange_integration.current_contrastive_atlas import ContrastiveAtlasProof
from ..goa_orange_integration.current_contrastive_set import CurrentSetProof
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from .observer import _external,_receiver,_COMMON_MISSING,DeclaredExternalQuery,ExternalSourceProof,IncomingReceiver,require,_sha


@dataclass(frozen=True)
class ContrastiveDeclaredQuery:
    query:DeclaredExternalQuery
    facets:tuple
    provenance:str


@dataclass(frozen=True)
class ContrastivePlanRefs:
    fit:tuple
    selection:tuple
    residual:tuple
    held_query:int
    held_candidates:tuple


@dataclass(frozen=True)
class ContrastiveModelObservation:
    binding_sha:str
    mode:str
    model_bytes:int
    selected_reg:float
    selection_mrr:float
    converged:bool
    support_refs:tuple


@dataclass(frozen=True)
class ContrastiveCandidateObservation:
    anchor:str
    identity:str
    status:str
    distance:float|None
    source_ref:int


@dataclass(frozen=True)
class ContrastiveRankObservation:
    status:str
    query_source_ref:int|None
    rows:tuple
    numeric_order:tuple
    identity_matches:tuple
    binding_sha:str|None
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class ContrastiveCalibrationObservation:
    binding_sha:str
    query_group:int|None
    projection_binding_sha:str|None
    risk:tuple
    mode:str
    threshold:float|None
    group_count:int
    rank:int
    residual_bindings:tuple
    residual_source_refs:tuple
    selected_candidates:tuple
    exchangeability_verified:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class ContrastiveObserverPreflight:
    status:str
    advisory_sha:str|None
    external_status:str|None
    external_declared:tuple
    external_proofs:tuple
    declared_plan_refs:ContrastivePlanRefs|None
    model:ContrastiveModelObservation|None
    ranking:ContrastiveRankObservation|None
    calibration:ContrastiveCalibrationObservation|None
    external_source_calls:int
    external_source_bytes:int
    native:IncomingReceiver|None
    missing:tuple
    diagnostic_binding_sha:str|None
    boundary:str='independent_current_contrastive_hint_and_native_metadata_only'
    old_skill_current_positive:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    source_authenticated:bool=field(default=False,init=False)
    source_association_verified:bool=field(default=False,init=False)
    native_role_lease:None=field(default=None,init=False)
    actual_native_admission:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)
    physical_ticks_added:int=field(default=0,init=False)
    readout_changes:int=field(default=0,init=False)


_MISSING=(*_COMMON_MISSING,'contrastive_rank_or_set_is_not_native_identity_or_factual_source')
_COMPLETE=('numeric_ranking_only','candidate_set_only','insufficient_groups_full_set')
_PARTIAL=('partial_numeric_ranking_only','unqualified_query','query_witness_group_overlap')


def _index(i,n):
    require(type(i)is int and 0<=i<n,'out-of-range contrastive proof reference')
    return i


def _plans(doc,declared):
    d=doc['declared_plan_refs'];n=len(declared)
    require(type(d)is dict and set(d)=={'fit','selection','residual','held'},'invalid contrastive declared plan references')
    def pairs(xs):
        require(type(xs)is list,'typed contrastive paired declarations')
        out=[]
        for x in xs:
            require(type(x)is list and len(x)==3 and type(x[2])is int and 0<=x[2]<2**31,'invalid contrastive paired group')
            out.append((_index(x[0],n),_index(x[1],n),x[2]))
        return tuple(out)
    fit,selection,residual=(pairs(d[k])for k in ('fit','selection','residual'))
    held=d['held'];require(type(held)is list and len(held)==2 and type(held[1])is list and 1<=len(held[1])<=256,'bounded held contrastive declarations')
    query=_index(held[0],n);candidates=tuple(_index(i,n)for i in held[1])
    seen={query,*candidates,*(i for x,y,_ in (*fit,*selection,*residual)for i in (x,y))}
    require(seen==set(range(n)),'unreferenced contrastive declared query')
    return ContrastivePlanRefs(fit,selection,residual,query,candidates)


def _proof_reference(i,declared_index,declarations,proofs,used,*,observed=False):
    j=_index(i,len(proofs));k=_index(declared_index,len(declarations));q=declarations[k].query;p=proofs[j]
    require(p.block==q.chart and p.role==(q.scope,q.context,q.knowledge_time,q.predicate,q.from_role,q.input_identity,q.to_role)and
            (p.query_sha is None or p.query_sha==q.query_sha)and _sha(p.frame_sha),'contrastive exact source role/scope reference mismatch')
    require(all(len(pin)==5 and type(pin[0])is str and type(pin[1])is int and pin[1]>=0 and type(pin[2])is str and _sha(pin[3])and _sha(pin[4])for pin in p.pins),'invalid contrastive source pin')
    if observed:require(p.status=='observed'and bool(p.pins),'contrastive support is not current observed evidence')
    used.add(j);return j


def _actual_declared(spec,request,d):
    q=Query.parse(request.packet);o=q.orientations[0];r=d.query
    require((r.chart,r.query_sha,r.scope,r.context,r.knowledge_time,r.predicate,r.from_role,r.to_role,r.input_identity,
             r.expected_anchor,r.expected_identity,r.external_cue64_sha,d.facets,d.provenance)==
            (spec.key,sha256(q.wire()).hexdigest(),q.scope,q.context,q.time,o.predicate,o.from_role,o.to_role,o.identity,
             request.anchor,request.identity,sha256(encode(q.cue64)).hexdigest(),spec.labels,q.provenance),
            'contrastive declared source request differs from actual explicit proof/caller')


def _same_evidence(parsed,actual):
    return (parsed.block,parsed.query_sha,parsed.frame_sha,parsed.status,parsed.pins,parsed.role)==(
            getattr(actual,'block',None),getattr(actual,'query_sha',None),actual.frame_sha,actual.status,actual.pins,actual.role)


def _metadata(doc,proof,query,candidates,query_group):
    require(doc.get('version')=='goa.contrastive-advisory.v1','unrecognized contrastive advisory version')
    base,proofs=_external(doc);raw=doc['declared_queries']
    declarations=tuple(ContrastiveDeclaredQuery(q,tuple(r['labels']),r['provenance'])for q,r in zip(base,raw,strict=True))
    require(all(_sha(q.query.query_sha)and _sha(q.query.external_cue64_sha)and 1<=len(q.facets)<=64 for q in declarations),'invalid contrastive declared query metadata')
    refs=_plans(doc,declarations);used=set();status=doc['status'];model=None;ranking=None;cal=None;group_bound=True
    source_model=proof.orientation if type(proof)is CurrentSetProof else proof
    require(doc['namespace']==source_model.namespace,'contrastive advisory namespace mismatch')
    residual=proof.residual if type(proof)is CurrentSetProof else ()
    for given,decl in ((source_model.fit,refs.fit),(source_model.select,refs.selection),(residual,refs.residual)):
        require(len(given)==len(decl),'contrastive declaration omitted explicit paired observation')
        for p,(i,j,g)in zip(given,decl,strict=True):
            require(p.group==g,'contrastive declared group differs from explicit observations')
            _actual_declared(source_model.specs[0],p.left,declarations[i]);_actual_declared(source_model.specs[1],p.right,declarations[j])
    _actual_declared(source_model.specs[0],query,declarations[refs.held_query])
    for r,i in zip(candidates,refs.held_candidates,strict=True):_actual_declared(source_model.specs[1],r,declarations[i])
    m=doc['model']
    if m is not None:
        require(m['binding']==source_model.binding_sha and m['mode']==source_model.mode and m['bytes']==source_model.model.model_bytes and
                m['selected_reg']==source_model.model.regularization and m['selection_mrr']==source_model.selection_mrr and m['converged'] is source_model.model.converged and
                isfinite(m['selected_reg'])and isfinite(m['selection_mrr']),'invalid reissued contrastive model metadata')
        support=m['support_refs'];pairs=(*refs.fit,*refs.selection);require(type(support)is list and len(support)==len(pairs),'incomplete contrastive support reference table')
        joined=[]
        for v,(l,r,g),support_row in zip(support,pairs,source_model.support,strict=True):
            require(type(v)is list and len(v)==2,'invalid paired support reference')
            a=_proof_reference(v[0],l,declarations,proofs,used,observed=True);b=_proof_reference(v[1],r,declarations,proofs,used,observed=True)
            require(_same_evidence(proofs[a],support_row[2])and _same_evidence(proofs[b],support_row[3]),'contrastive model support frame/pins differ from requalified proof')
            joined.append((a,b))
        model=ContrastiveModelObservation(m['binding'],m['mode'],m['bytes'],m['selected_reg'],m['selection_mrr'],m['converged'],tuple(joined))
    v=doc['ranking']
    if v is not None:
        require(v['factual_match_verified']is False,'contrastive numeric rank cannot assert factual match')
        qr=v['query_source'];qs=None if qr is None else _proof_reference(qr,refs.held_query,declarations,proofs,used)
        rows=v['rows'];require(type(rows)is list and (len(rows)==len(refs.held_candidates)if v['status']in ('numeric_ranking_only','partial_numeric_ranking_only')else not rows),'contrastive held row inventory mismatch')
        out=[]
        for z,i in zip(rows,refs.held_candidates):
            q=declarations[i].query
            require((z['anchor'],z['identity'])==(q.expected_anchor,q.expected_identity),'contrastive returned candidate identity mismatch')
            distance=z['distance'];valid=z['status']=='numeric_candidate'
            require((type(distance)in (float,int)and isfinite(distance))if valid else distance is None,'invalid contrastive numerical candidate score')
            p=_proof_reference(z['source'],i,declarations,proofs,used,observed=valid)
            out.append(ContrastiveCandidateObservation(z['anchor'],z['identity'],z['status'],distance,p))
        order=tuple(z.anchor for z in sorted((z for z in out if z.distance is not None),key=lambda z:(z.distance,z.anchor)))
        matches=tuple(z.anchor for z in out if z.status=='numeric_candidate'and z.identity==declarations[refs.held_query].query.expected_identity)
        require(tuple(v['numeric_order'])==order and tuple(v['identity_matches'])==matches,'altered contrastive numerical rank or identity labels')
        if v['status'] in ('numeric_ranking_only','partial_numeric_ranking_only'):
            require(qs is not None and proofs[qs].status=='observed'and _sha(v['binding']),'missing qualified contrastive query/rank binding')
            q=declarations[refs.held_query].query
            expected=sha256(encode(dict(version='goa.current-contrastive-ranking.v1',model=source_model.binding_sha,
                query=(q.expected_anchor,q.expected_identity,q.query_sha),query_frame=proofs[qs].frame_sha,
                rows=tuple((z.anchor,z.identity,z.status,z.distance,proofs[z.source_ref].frame_sha,proofs[z.source_ref].pins,proofs[z.source_ref].role)for z in out),
                order=order,identity_matches=matches))).hexdigest()
            require(v['binding']==expected,'contrastive rank binding differs from exact current source references')
            if v['status']=='numeric_ranking_only':require(len(order)==len(out)==len(refs.held_candidates),'incomplete qualified contrastive ranking')
        else:require(v['binding'] is None,'unqualified contrastive rank claims numerical binding')
        ranking=ContrastiveRankObservation(v['status'],qs,tuple(out),order,matches,v['binding'])
    c=doc['calibration']
    if type(proof)is CurrentSetProof:
        # G105 originally omitted query_group and projection binding, which
        # allowed distinct declared groups to verify the same wire. Observe
        # calibration only once both are explicitly bound by the reissuer.
        group_bound=('query_group'in doc and 'projection_binding'in doc and type(doc['query_group'])is int and doc['query_group']==query_group)
        if c is None:group_bound=group_bound and doc.get('projection_binding')is None
        if c is not None:
            require(c['exchangeability_verified']is False and c['binding']==proof.binding_sha and model is not None and ranking is not None and ranking.status=='numeric_ranking_only'and
                    tuple(c['risk'])==proof.calibration.risk and c['mode']==proof.calibration.mode and c['threshold']==proof.calibration.threshold and c['rank']==proof.calibration.order_rank and
                    tuple(c['residual_bindings'])==proof.residual_bindings,'invalid contrastive calibration metadata')
            rrs=c['residual_source_refs'];groups={}
            for i,j,g in refs.residual:groups.setdefault(g,[]).append(j)
            require(c['group_count']==len(groups)and len(rrs)==len(refs.residual)and len(c['residual_bindings'])==len(refs.residual)and all(_sha(k)for k in c['residual_bindings']),'incomplete residual proof inventory')
            joined=[]
            for row,(i,j,g),original_refs in zip(rrs,refs.residual,proof.residual_evidence_refs,strict=True):
                indexes=(i,*groups[g]);require(len(row)==len(indexes),'incomplete residual candidate references')
                current=tuple(_proof_reference(p,d,declarations,proofs,used,observed=True)for p,d in zip(row,indexes,strict=True))
                require(all(_same_evidence(proofs[p],proof.residual_evidence[i])for p,i in zip(current,original_refs,strict=True)),'contrastive residual source proof differs from requalified calibration')
                joined.append(current)
            selected=tuple(c['selected']);all_candidates=tuple(x.anchor for x in ranking.rows)
            require(len(set(selected))==len(selected)and tuple(x for x in all_candidates if x in selected)==selected,'calibrated candidate set outside explicit held inventory')
            if c['threshold']is None:require(status=='insufficient_groups_full_set'and selected==all_candidates,'insufficient group support cannot narrow explicit candidates')
            else:require(status=='candidate_set_only'and isfinite(c['threshold']),'invalid calibrated candidate set status')
            projection=doc.get('projection_binding')
            expected=sha256(encode(dict(version='goa.current-contrastive-set-projection.v1',cal=c['binding'],rank=ranking.binding_sha,group=query_group,candidates=selected))).hexdigest()
            group_bound=group_bound and projection==expected
            cal=ContrastiveCalibrationObservation(c['binding'],doc.get('query_group'),projection,tuple(c['risk']),c['mode'],c['threshold'],c['group_count'],c['rank'],tuple(c['residual_bindings']),tuple(joined),selected)
    else:
        require(c is None and doc.get('query_group')is None,'raw contrastive rank cannot assert calibration group')
        group_bound=('query_group'in doc and 'projection_binding'in doc and doc['projection_binding']==(None if ranking is None else ranking.binding_sha))
    require(used==set(range(len(proofs))),'unreferenced contrastive source proof')
    if status in _COMPLETE:
        require(model is not None and ranking is not None and ranking.status=='numeric_ranking_only'and
                ((type(proof)is CurrentSetProof and cal is not None)or(type(proof)is ContrastiveAtlasProof and cal is None and status=='numeric_ranking_only')),'incomplete current contrastive advisory')
    return declarations,proofs,refs,model,ranking,cal,group_bound


def _inspect_contrastive_observer(body,*,proof,query,candidates,wire,receiver,query_group,max_reads,engine):
    """Independent exact G105 reissue and actual N46 observer metadata only.

    G94/N46/N48 remain separate APIs. This takes no incoming native C/ZAP,
    source mapping, role addresses or old-skill assertion from the caller.
    Caller serializes the external body and already-open actual stock owner.
    """
    require(type(body)is KnowledgeBody and type(receiver)is NKB2GeometryPort,'explicit external body and exact stock receiver required')
    require(type(proof)in (ContrastiveAtlasProof,CurrentSetProof),'exact current contrastive proof type required')
    require(type(engine)is str and engine in ('legacy','union') and (engine=='legacy'or type(proof)is CurrentSetProof),'union observer requires calibrated CurrentSetProof; raw rank remains legacy')
    require(type(wire)is bytes and 1<=len(wire)<=8<<20,'bounded contrastive advisory wire')
    owner=body._owner;epoch=len(body._journal)
    current=issue_contrastive_advisory(body,proof=proof,query=query,candidates=candidates,query_group=query_group,max_reads=max_reads,engine=engine)
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during contrastive advisory reissue')
    doc=decode(current.wire,8<<20);calls=doc['actual_source_calls'];bytes_=doc['actual_source_bytes']
    require(type(calls)is int and calls>=0 and type(bytes_)is int and bytes_>=0,'invalid actual contrastive source accounting')
    if current.wire!=wire:
        return ContrastiveObserverPreflight('contrastive_advisory_stale_or_altered',None,None,(),(),None,None,None,None,calls,bytes_,None,('exact_current_G105_advisory',*_MISSING),None)
    declarations,proofs,refs,model,ranking,cal,group_bound=_metadata(doc,proof,query,candidates,query_group)
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during contrastive proof validation')
    adv=sha256(current.wire).hexdigest();external_status=doc['status'];native=None
    if not group_bound:
        status='contrastive_calibration_group_binding_missing'if type(proof)is CurrentSetProof else'contrastive_projection_binding_missing';missing=('exact_declared_query_group_and_projection_binding',)
    elif external_status not in _COMPLETE:
        status='contrastive_scope_partial'if external_status in _PARTIAL else'contrastive_scope_refused';missing=('complete_current_contrastive_candidate_inventory',)
    else:
        try:status,native,missing=_receiver(receiver)
        except (ValueError,RuntimeError,TypeError,KeyError,IndexError,AttributeError)as e:status='native_receiver_refused';native=None;missing=(str(e),)
    if cal is not None:
        missing+=('calibration_exchangeability_not_verified',)
        if cal.threshold is None:missing+=('calibration_insufficient_groups_full_explicit_set',)
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during contrastive observer preflight')
    missing+=_MISSING
    seal=sha256(encode(dict(version='goa.contrastive-observer-preflight.v1',advisory=adv,status=status,
        native=None if native is None else asdict(native),missing=missing))).hexdigest()
    return ContrastiveObserverPreflight(status,adv,external_status,declarations,proofs,refs,model,ranking,cal,calls,bytes_,native,missing,seal)


def inspect_current_contrastive_observer(body,*,proof,query,candidates,wire,receiver,query_group=None,max_reads=4096):
    """N49 existing explicit legacy-only observer; no engine override."""
    return _inspect_contrastive_observer(body,proof=proof,query=query,candidates=candidates,wire=wire,receiver=receiver,query_group=query_group,max_reads=max_reads,engine='legacy')

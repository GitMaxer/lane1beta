"""One external source-current context batch and one stock metadata read."""
from dataclasses import dataclass,field,asdict
from hashlib import sha256
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode,Query
from ..goa_orange_integration.contextual_progressive_advisory import (VERSION,_MAX_WIRE,
    issue_contextual_progressive_advisory,_plan_policy,_declared_plan)
from ..goa_orange_integration.multi_calibrated_progressive_context import CalibratedProgressiveContext
from ..goa_orange_integration.batch_current_progressive_set import ProgressiveSetRequest
from ..goa_orange_integration.current_contrastive_set import CurrentSetProof,_requests
from ..goa_orange_integration.current_contrastive_atlas import ContrastiveAtlasProof
from ..goa_orange.cross_space import RegionSpec
from ..goa_orange_integration.current_fpe_alignment import FPEAnchorPair
from ..goa_orange_integration.observed_facet_bounds import FacetRequest
from .observer import _receiver,IncomingReceiver,require,_sha
from .calibrated_interval_observer import _metadata,_SETS,_MISSING
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort

@dataclass(frozen=True)
class ContextualProgressiveObserverRequest:
    contexts:tuple
    wire:bytes
    engine:str='multi'
    max_reads:int=4096

@dataclass(frozen=True)
class ContextualPlanObservation:
    declared_plan:bytes
    actual_new_source_calls:int
    actual_new_source_bytes:int
    standalone_equivalent_source_calls:int
    standalone_equivalent_source_bytes:int
    dependencies:tuple
    declarations:tuple
    proofs:tuple
    refs:object
    model:object
    calibration:object
    ranking:object

@dataclass(frozen=True)
class ContextObservation:
    key:str
    status:str
    calibration_sha:str
    model_sha:str
    plans:tuple
    actual_new_source_calls:int
    actual_new_source_bytes:int
    standalone_equivalent_source_calls:int
    standalone_equivalent_source_bytes:int
    residual_ranks_recomputed:bool|None

@dataclass(frozen=True)
class ContextualProgressiveObserverPreflight:
    status:str
    advisory_sha:str|None
    external_status:str|None
    contexts:tuple
    external_source_calls:int
    external_source_bytes:int
    standalone_equivalent_source_calls:int
    standalone_equivalent_source_bytes:int
    source_sharing:bytes|None
    standalone_plan_source_calls:int
    standalone_plan_source_bytes:int
    native:IncomingReceiver|None
    missing:tuple
    diagnostic_binding_sha:str|None
    boundary:str='independent_current_context_batch_numeric_set_and_stock_metadata_only'
    source_authenticated:bool=field(default=False,init=False)
    source_association_verified:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    exchangeability_verified:bool=field(default=False,init=False)
    old_skill_current_positive:bool=field(default=False,init=False)
    native_role_lease:None=field(default=None,init=False)
    actual_native_admission:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)
    physical_ticks_added:int=field(default=0,init=False)
    readout_changes:int=field(default=0,init=False)

def _count(v):
    require(type(v)is int and v>=0,'invalid actual/standalone context accounting');return v

def _parts(r):
    # Reuse the already bounded exact raw policy/role/source commitment for
    # every explicit G123 plan, without reading HKB or caller wire.
    from .typed_observer_dispatch import commit_typed_observer_request,CalibratedProgressiveObserverRequest
    require(type(r.contexts)is tuple and 1<=len(r.contexts)<=8 and
        (r.engine in ('multi','multi_orientation')or (r.engine=='single'and len(r.contexts)==1))and
        all(type(c)is CalibratedProgressiveContext and type(c.key)is str and 1<=len(c.key)<=256 and
            type(c.proof)is CurrentSetProof and type(c.requests)is tuple and 1<=len(c.requests)<=64 for c in r.contexts)and
        len({c.key for c in r.contexts})==len(r.contexts)and sum(len(c.requests)for c in r.contexts)<=64,'bounded explicit contextual request')
    m=r.contexts[0].proof.orientation
    require(type(m)is ContrastiveAtlasProof and all(type(c.proof.orientation)is ContrastiveAtlasProof for c in r.contexts),'exact contextual orientations')
    if r.engine=='multi_orientation':
        support=lambda p:(p.namespace,p.specs,p.fit,p.select)
        require(all(support(c.proof.orientation)==support(m)for c in r.contexts),'identical typed FIT/SEL source support required')
    else:require(all(c.proof.orientation==m for c in r.contexts),'identical current orientation required')
    refs=[];raw=0;expanded=0
    for c in r.contexts:
        require(all(type(q)is ProgressiveSetRequest and type(q.candidates)is tuple and 1<=len(q.candidates)<=256 for q in c.requests),
            'bounded contextual plan shape')
        # Bound actual aggregate raw input, no arbitrary oversized wire hashing
        # or plan fingerprint before preflight.
        allrefs=tuple(p for q in c.requests for p in (q.query,*q.candidates))
        require(all(type(p)is FacetRequest and type(p.packet)is bytes for p in allrefs),'exact contextual plan references')
        refs.extend(allrefs);raw+=sum(len(p.packet)for p in allrefs)
        require(type(m.fit)is tuple and type(m.select)is tuple and type(c.proof.residual)is tuple and 1<=len(m.fit)+len(m.select)<=128 and len(c.proof.residual)<=63,'bounded context support')
        support=(*m.fit,*m.select,*c.proof.residual)
        require(len(support)<=191,'bounded contextual commitment support')
        require(all(type(z)is FPEAnchorPair and all(type(p)is FacetRequest and type(p.packet)is bytes for p in (z.left,z.right))for z in support),'bounded typed context commitment support')
        require(type(m.specs)is tuple and len(m.specs)==2 and all(type(z)is RegionSpec and type(z.packets)is tuple and all(type(p)is bytes for p in z.packets)for z in m.specs),'bounded context chart packets')
        expanded+=len(c.requests)*(sum(len(p.packet)for z in support for p in (z.left,z.right))+sum(len(v)for z in m.specs for v in z.packets))
    require(len(refs)<=4096 and raw<=16<<20 and expanded+raw<=64<<20,'bounded aggregate contextual commitment inventory')
    return tuple((c.key,c.proof.binding_sha,tuple(commit_typed_observer_request(CalibratedProgressiveObserverRequest(
        proof=c.proof,query=q.query,candidates=q.candidates,query_group=q.query_group,budget_bits=q.budget_bits,
        wire=b'context-plan-no-wire',policy=q.policy,round_width=q.round_width,max_depth=q.max_depth,
        stop_when_converged=q.stop_when_converged,max_reads=r.max_reads)).digest for q in c.requests))for c in r.contexts)

def _validate(body,doc,contexts,engine,max_reads):
    require(doc['version']==VERSION and doc['requested_engine']==engine and doc['max_reads']==max_reads and
        doc['namespace']==contexts[0].proof.orientation.namespace and len(doc['contexts'])==len(contexts)and
        all(doc[k]is False for k in ('source_authenticated','exchangeability_verified','factual_match_verified','execution_permitted')),
        'contextual source contract mismatch')
    calls,bytes_=(_count(doc[k])for k in ('actual_source_calls','actual_source_bytes'))
    logical,logical_bytes=(_count(doc[k])for k in ('standalone_equivalent_source_calls','standalone_equivalent_source_bytes'))
    require(doc['standalone_equivalent_basis']==('separate_G123_plans'if engine=='single'else'separate_G131_context_batches'),'ambiguous standalone accounting basis')
    out=[];eligible=doc['status']=='complete'
    for c,row in zip(contexts,doc['contexts'],strict=True):
        require((row['key'],row['requested_calibration'],row['requested_model'])==(c.key,c.proof.binding_sha,c.proof.orientation.binding_sha)
            and len(row['plans'])==len(c.requests),'context identity/order mismatch')
        ca,cb,la,lb=(_count(row[k])for k in ('actual_new_source_calls','actual_new_source_bytes',
            'standalone_equivalent_source_calls','standalone_equivalent_source_bytes'))
        require(row['residual_ranks_recomputed']is None or type(row['residual_ranks_recomputed'])is bool,'invalid residual rank memo diagnostic')
        eligible=eligible and row['status']=='complete'
        plans=[]
        for q,p in zip(c.requests,row['plans'],strict=True):
            decl=p['declared']
            require(encode(decl)==encode(_declared_plan(c,q,max_reads)),'context plan declared role/order/policy mismatch')
            a,b=(_count(p[k])for k in ('actual_new_source_calls','actual_new_source_bytes'))
            deps=tuple(tuple(v)for v in p['residual_and_plan_dependencies'])
            require(len(deps)<=4096 and all(len(v)==2 and all(_sha(w)for w in v)for v in deps)and
                deps==tuple(sorted(deps))and len({v[0]for v in deps})==len(deps),'invalid actual context dependency digest')
            receipt=p['receipt']
            if receipt is None:
                require(row['status']!='complete' and not deps and a==b==0,'unissued context plan claims evidence')
                eligible=False;plans.append(ContextualPlanObservation(encode(decl),0,0,0,0,(),(),(),None,None,None,None));continue
            require(row['status']=='complete' and 'actual_source_calls'not in receipt and 'actual_source_bytes'not in receipt,'refused context or duplicate actual child source claim')
            require(encode(receipt['declared_queries'])==encode(decl['declared_queries'])and
                encode(receipt['declared_plan_refs'])==encode(decl['declared_plan_refs']),'nested context declared proof mismatch')
            pl,pb=(_count(receipt[k])for k in ('standalone_equivalent_source_calls','standalone_equivalent_source_bytes'))
            require(a<=pl and b<=pb and len(deps)<=pl,'invalid actual/standalone plan costs')
            declarations,proofs,refs,m,cal,rank,complete,valid=_metadata(receipt,c.proof,q.query,q.candidates,q.query_group,_plan_policy(c.proof,q,max_reads),True)
            # All observed per-plan receipt sources must be either original
            # orientation support (rebuilt separately) or an actual pool
            # dependency by canonical packet/frame digest.
            # BlockEvidence does NOT expose an independent query digest.
            # Resolve through N55's independently checked explicit declaration
            # indexes, not a role label or a fabricated query attribute.
            framepairs=set(deps)
            def dep(index,declindex):
                if index is None:return
                token=(declarations[declindex].query.query_sha,proofs[index].frame_sha)
                require(token in framepairs,'context evidence omitted from actual dependencies')
            if cal is not None:
                groups={}
                for i,j,g in refs.residual:groups.setdefault(g,[]).append(j)
                for indices,(i,j,g)in zip(cal.residual_source_refs,refs.residual,strict=True):
                    for a0,b0 in zip(indices,(i,*groups[g]),strict=True):dep(a0,b0)
            dep(rank.query_source_ref,refs.held_query)
            for item,j in zip(rank.rows,refs.held_candidates):dep(item.source_ref,j)
            eligible=eligible and valid and complete and rank.status in _SETS
            plans.append(ContextualPlanObservation(encode(decl),a,b,pl,pb,deps,declarations,proofs,refs,m,cal,rank))
        require(sum(p.actual_new_source_calls for p in plans)<=ca and sum(p.actual_new_source_bytes for p in plans)<=cb,
            'context actual incremental plan counts exceed context')
        out.append(ContextObservation(c.key,row['status'],row['requested_calibration'],row['requested_model'],tuple(plans),ca,cb,la,lb,row['residual_ranks_recomputed']))
    share=doc['source_sharing']
    if engine=='single':
        require(share['kind']=='single_calibration','unexpected single source sharing')
        sc,sb=(_count(share[k])for k in ('shared_model_and_residual_calls','shared_model_and_residual_bytes'))
        require(calls==sc+sum(r.actual_new_source_calls for r in out)and bytes_==sb+sum(r.actual_new_source_bytes for r in out),'single actual source cost mismatch')
        require(_count(share['source_serializations'])==calls and _count(share['residual_and_plan_inspected'])>=0,'single source serialization accounting mismatch')
        require(logical==sum(p.standalone_equivalent_source_calls for r in out for p in r.plans)and
            logical_bytes==sum(p.standalone_equivalent_source_bytes for r in out for p in r.plans),'single standalone plan totals mismatch')
    else:
        require(share['kind']==('multi_calibration'if engine=='multi'else'multi_orientation'),'unexpected multi source sharing')
        sc,sb=(_count(share[k])for k in ('shared_model_calls','shared_model_bytes'))
        require(calls==sc+sum(r.actual_new_source_calls for r in out)and bytes_==sb+sum(r.actual_new_source_bytes for r in out),'multi actual source cost mismatch')
        require(_count(share['residual_rank_batches'])==sum(r.residual_ranks_recomputed is True for r in out),'multi residual rank memo batch accounting mismatch')
        if engine=='multi_orientation':
            # Shared raw source support does not make independent model fits
            # or residual calculations interchangeable. G134 reports a
            # model only via its actual reissued context; stale model rows
            # do not contribute a qualified numeric receipt.
            derived=_count(share['models_derived']);coefficient_bytes=_count(share['derived_coefficient_bytes'])
            model_keys={(c.proof.orientation.mode,c.proof.orientation.regs,c.proof.orientation.maxiter)for c in contexts}
            observed_rows=any(r.residual_ranks_recomputed is not None for r in out)
            require(derived==(len(model_keys)if observed_rows else 0),'distinct context model-computation count mismatch')
            if observed_rows:
                common=contexts[0].proof.orientation
                packets={Query.parse(p.packet).wire()for z in (*common.fit,*common.select)for p in (z.left,z.right)}
                require(sc==len(packets),'actual common typed model acquisition count mismatch')
            dim=2*len(contexts[0].proof.orientation.specs[0].labels)
            widths={'raw_diagonal':dim,'cross_diagonal':2*dim,'cross_full':dim*dim+dim}
            require(all(k[0]in widths for k in model_keys),'unsupported contextual model coefficient geometry')
            # Exact dimension-derived selected model coefficient budget, even
            # when a caller's old model was stale (no coefficient value claim).
            expected_bytes=8*sum(widths[k[0]]for k in model_keys)if observed_rows else 0
            require(coefficient_bytes==expected_bytes,'independent context model coefficient byte accounting mismatch')
            residual_keys=set()
            for c,r in zip(contexts,out,strict=True):
                if r.residual_ranks_recomputed is None:continue
                if r.status=='stale_or_unqualified_model':
                    require(r.residual_ranks_recomputed is False and all(p.ranking is None for p in r.plans),'stale local model claims residual computation')
                    continue
                m=c.proof.orientation
                require(m.model.dimension==dim and m.model.model_bytes==8*widths[m.mode],'current context model coefficient shape mismatch')
                key2=(m.binding_sha,_requests(m,c.proof.residual))
                require(r.residual_ranks_recomputed==(key2 not in residual_keys),'context-specific model/residual memo identity mismatch')
                residual_keys.add(key2)
        require(logical==sum(r.standalone_equivalent_source_calls for r in out)and logical_bytes==sum(r.standalone_equivalent_source_bytes for r in out),'standalone context totals mismatch')
    pc,pb=(_count(doc[k])for k in ('standalone_plan_source_calls','standalone_plan_source_bytes'))
    require(pc==sum(p.standalone_equivalent_source_calls for r in out for p in r.plans)and pb==sum(p.standalone_equivalent_source_bytes for r in out for p in r.plans),
        'standalone individual plan totals mismatch')
    return tuple(out),eligible,calls,bytes_,logical,logical_bytes,encode(share),pc,pb

def inspect_current_contextual_progressive_observer(body,*,contexts,wire,receiver,engine='multi',max_reads=4096):
    require(type(body)is KnowledgeBody and type(receiver)is NKB2GeometryPort and type(wire)is bytes and 1<=len(wire)<=_MAX_WIRE,
        'explicit exact body and stock receiver and bounded contextual wire')
    owner=body._owner;epoch=len(body._journal)
    current=issue_contextual_progressive_advisory(body,contexts=contexts,engine=engine,max_reads=max_reads)
    doc=decode(current.wire,_MAX_WIRE);calls=doc['actual_source_calls'];bts=doc['actual_source_bytes']
    if current.wire!=wire:
        return ContextualProgressiveObserverPreflight('contextual_advisory_stale_or_altered',None,None,(),calls,bts,0,0,None,0,0,None,
            ('exact_current_contextual_advisory',*_MISSING),None)
    return _finish_contextual_current(body,doc,contexts,engine,max_reads,receiver,owner,epoch,sha256(current.wire).hexdigest())

def _finish_contextual_current(body,doc,contexts,engine,max_reads,receiver,owner,epoch,adv,*,seal_version='goa.contextual-progressive-observer.v1'):
    # Private only: caller has just independently reissued the complete
    # actual current source batch and compared exact canonical transport.
    rows,eligible,calls,bts,logical,logical_bytes,share,pc,pb=_validate(body,doc,contexts,engine,max_reads)
    require(body._owner is owner and len(body._journal)==epoch,'source changed during contextual validation')
    native=None
    if not eligible:
        status='contextual_scope_not_all_complete';missing=('all_explicit_context_plans_current_and_complete',)
    else:
        try:status,native,missing=_receiver(receiver)
        except (ValueError,RuntimeError,TypeError,KeyError,IndexError,AttributeError)as e:status='native_receiver_refused';missing=(str(e),)
    require(body._owner is owner and len(body._journal)==epoch,'source changed during contextual stock observation')
    missing+=_MISSING
    seal=sha256(encode(dict(version=seal_version,advisory=adv,status=status,
        native=None if native is None else asdict(native),missing=missing))).hexdigest()
    return ContextualProgressiveObserverPreflight(status,adv,doc['status'],rows,calls,bts,logical,logical_bytes,share,pc,pb,native,missing,seal)

"""Opt-in readout-neutral directed-cell current advisory and stock metadata."""
from dataclasses import dataclass,field,asdict
from hashlib import sha256
from math import isfinite
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from ..goa_orange_integration.directed_cell_advisory import issue_directed_cell_advisory,VERSION,QUALIFIED
from ..goa_orange_integration.current_contrastive_atlas import ContrastiveAtlasProof
from ..goa_orange_integration.triangular_facet_wire import decode_triangle_wire,encode_triangle_wire
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from .observer import _external,_receiver,_COMMON_MISSING,IncomingReceiver,require,_sha
from .contrastive_observer import ContrastiveDeclaredQuery,ContrastiveModelObservation,_plans,_actual_declared,_proof_reference,_same_evidence

@dataclass(frozen=True)
class DirectedCellObservation:
    anchor:str
    identity:str
    status:str
    source_ref:int
    depths:tuple
    known_facets:tuple
    cell_sha:str|None
    lower:float|None
    upper:float|None
    box_lower:float|None
    box_upper:float|None
    exact_score:float|None

@dataclass(frozen=True)
class DirectedRankingObservation:
    status:str
    query_source_ref:int|None
    rows:tuple
    numeric_winner:str|None
    possible:tuple
    box_winner:str|None
    binding_sha:str|None
    logical_bits:int
    cell_wire_bytes:int
    exact_local_scores:int
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class DirectedCellObserverPreflight:
    status:str
    advisory_sha:str|None
    external_status:str|None
    external_declared:tuple
    external_proofs:tuple
    declared_plan_refs:object
    model:ContrastiveModelObservation|None
    ranking:DirectedRankingObservation|None
    external_source_calls:int
    external_source_bytes:int
    native:IncomingReceiver|None
    missing:tuple
    diagnostic_binding_sha:str|None
    boundary:str='independent_current_directed_cell_hint_and_native_metadata_only'
    old_skill_current_positive:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    source_authenticated:bool=field(default=False,init=False)
    source_association_verified:bool=field(default=False,init=False)
    native_role_lease:None=field(default=None,init=False)
    actual_native_admission:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)
    physical_ticks_added:int=field(default=0,init=False)
    readout_changes:int=field(default=0,init=False)

_MISSING=(*_COMMON_MISSING,'directed_cell_rank_is_not_native_identity_or_factual_source')
_RANKED=('numeric_cell_ranking_only','partial_numeric_cell_ranking_only')
def _winners(rows,box=False):
    valid=[r for r in rows if r.lower is not None]
    if not valid:return None,tuple(r.anchor for r in rows)
    lk='box_lower' if box else 'lower';uk='box_upper' if box else 'upper'
    best=min(valid,key=lambda r:(getattr(r,uk),r.anchor));bound=getattr(best,uk)
    possible=tuple(r.anchor for r in rows if r.lower is None or getattr(r,lk)<=bound)
    return (best.anchor if len(valid)==len(rows)and all(r.anchor==best.anchor or bound<getattr(r,lk)for r in valid)else None),possible

def _metadata(doc,proof,query,candidates,depths,engine,exact_anchors,max_reads):
    require(doc['version']==VERSION and doc['namespace']==proof.namespace and doc['factual_match_verified']is False,'invalid directed advisory contract')
    expected_policy=dict(engine=engine,requested_depths=depths,exact_anchors=exact_anchors,max_reads=max_reads,
        requested_model=proof.binding_sha,mode=proof.mode,regs=proof.regs,maxiter=proof.maxiter)
    require(encode(doc['policy'])==encode(expected_policy),'directed requested policy mismatch')
    base,proofs=_external(doc);declarations=tuple(ContrastiveDeclaredQuery(q,tuple(r['labels']),r['provenance'])for q,r in zip(base,doc['declared_queries'],strict=True))
    refs=_plans(doc,declarations);used=set()
    require(not refs.residual and len(refs.held_candidates)==len(candidates),'directed explicit candidate inventory mismatch')
    for given,decl in ((proof.fit,refs.fit),(proof.select,refs.selection)):
        require(len(given)==len(decl),'directed omitted paired support')
        for p,(i,j,g)in zip(given,decl,strict=True):
            require(g==p.group,'directed declared support group mismatch')
            _actual_declared(proof.specs[0],p.left,declarations[i]);_actual_declared(proof.specs[1],p.right,declarations[j])
    _actual_declared(proof.specs[0],query,declarations[refs.held_query])
    for r,i in zip(candidates,refs.held_candidates,strict=True):_actual_declared(proof.specs[1],r,declarations[i])
    m=doc['model'];model=None;status=doc['status']
    require((m is not None)==(status in QUALIFIED),'directed current model status mismatch')
    if m is not None:
        require((m['binding'],m['mode'],m['bytes'],m['selected_reg'],m['selection_mrr'],m['converged'])==
            (proof.binding_sha,proof.mode,proof.model.model_bytes,proof.model.regularization,proof.selection_mrr,proof.model.converged),'directed current model mismatch')
        pairs=(*refs.fit,*refs.selection);require(len(m['support_refs'])==len(pairs)==len(proof.support),'incomplete directed model support')
        joined=[]
        for (u,v),(i,j,_),s in zip(m['support_refs'],pairs,proof.support,strict=True):
            a=_proof_reference(u,i,declarations,proofs,used,observed=True);b=_proof_reference(v,j,declarations,proofs,used,observed=True)
            require(_same_evidence(proofs[a],s[2])and _same_evidence(proofs[b],s[3]),'directed model current evidence mismatch')
            joined.append((a,b))
        model=ContrastiveModelObservation(m['binding'],m['mode'],m['bytes'],m['selected_reg'],m['selection_mrr'],m['converged'],tuple(joined))
    r=doc['ranking'];require(r['status']==status and r['factual_match_verified']is False,'directed ranking status mismatch')
    qs=None if r['query_source']is None else _proof_reference(r['query_source'],refs.held_query,declarations,proofs,used)
    require(len(r['rows'])==(len(candidates)if status in _RANKED else 0),'directed returned row inventory mismatch')
    rows=[];bits=wb=exact=0;complete=True
    for z,i,d in zip(r['rows'],refs.held_candidates,depths):
        q=declarations[i].query;require((z['anchor'],z['identity'])==(q.expected_anchor,q.expected_identity),'directed returned candidate identity mismatch')
        valid=z['status'] in ('numeric_interval_only','exact_numeric_score_only')
        s=_proof_reference(z['source'],i,declarations,proofs,used,observed=valid)
        require(type(z.get('known_facets'))is list,'missing or invalid explicit known-facet mask')
        actual=tuple(z['depths']);known=tuple(z['known_facets']);cell_sha=None
        values=tuple(z[k] for k in ('lower','upper','box_lower','box_upper'))
        if valid:
            require(len(actual)==len(d)==len(known)and all(type(k)is int and type(obs)is bool and k==(v if obs else 0)for k,v,obs in zip(actual,d,known,strict=True)), 'directed depth/known-facet policy mismatch')
            require(type(z['cell'])is str and len(z['cell'])<=65536,'bounded directed cell packet')
            wire=bytes.fromhex(z['cell']);cell=decode_triangle_wire(wire,engine='vectorized')
            require(encode_triangle_wire(cell)==wire and z['cell']==wire.hex() and tuple(cell.depths)==actual,'invalid canonical directed cell packet')
            cell_sha=sha256(wire).hexdigest();bits+=cell.logical_bits;wb+=len(wire)
            require(all(type(v)in (float,int)and isfinite(v)for v in values),'nonfinite directed bounds')
            l,h,bl,bh=values;require(bl<=l<=h<=bh,'invalid directed bounds ordering')
            if z['status']=='exact_numeric_score_only':
                require(z['anchor']in exact_anchors and all(known) and z['exact_score']==l==h==bl==bh,'invalid exact directed score policy')
                exact+=1
            else:require(z['exact_score']is None,'unrequested exact score')
            complete=complete and all(known)
        else:
            require(not actual and not known and z['cell']is None and all(v is None for v in values)and z['exact_score']is None,'refused candidate has numerical certificate')
            complete=False
        rows.append(DirectedCellObservation(z['anchor'],z['identity'],z['status'],s,actual,known,cell_sha,*values,z['exact_score']))
    require((bits,wb,exact)==(r['logical_bits'],r['cell_wire_bytes'],r['exact_local_scores']),'directed cell accounting mismatch')
    if status in _RANKED:
        require(qs is not None and proofs[qs].status=='observed'and model is not None,'missing qualified directed query')
        winner,possible=_winners(rows);bw,_=_winners(rows,True)
        require((winner,possible,bw)==(r['numeric_winner'],tuple(r['possible']),r['box_winner']),'directed interval winner mismatch')
        q=declarations[refs.held_query].query
        expected=sha256(encode(dict(version='goa.current-directed-cell-rank.v2',model=proof.binding_sha,
            query=(q.expected_anchor,q.expected_identity,q.query_sha),query_frame=proofs[qs].frame_sha,engine=engine,requested_depths=depths,
            exact_anchors=exact_anchors,rows=tuple((z.anchor,z.identity,z.status,proofs[z.source_ref].frame_sha,proofs[z.source_ref].pins,proofs[z.source_ref].role,z.depths,z.known_facets,
                z.cell_sha,z.lower,z.upper,z.box_lower,z.box_upper,z.exact_score)for z in rows),winner=winner,possible=possible,box=bw))).hexdigest()
        require(r['binding']==expected,'directed rank binding differs from exact current source references')
        require((status=='numeric_cell_ranking_only')==all(z.lower is not None for z in rows),'directed partial row status mismatch')
    else:
        require(r['binding'] is None and r['numeric_winner'] is None and r['box_winner'] is None and not r['possible'],'unqualified directed rank claims winner')
    require(used==set(range(len(proofs))),'unreferenced directed source proof')
    return declarations,proofs,refs,model,DirectedRankingObservation(status,qs,tuple(rows),r['numeric_winner'],tuple(r['possible']),
        r['box_winner'],r['binding'],bits,wb,exact),complete

def inspect_current_directed_cell_observer(body,*,proof,query,candidates,depths,wire,receiver,engine='fast',exact_anchors=(),max_reads=4096):
    require(type(body)is KnowledgeBody and type(receiver)is NKB2GeometryPort and type(proof)is ContrastiveAtlasProof,'explicit exact external body/model and stock receiver')
    require(type(wire)is bytes and 1<=len(wire)<=8<<20,'bounded directed advisory wire')
    owner=body._owner;epoch=len(body._journal)
    args=dict(proof=proof,query=query,candidates=candidates,depths=depths,engine=engine,exact_anchors=exact_anchors,max_reads=max_reads)
    current=issue_directed_cell_advisory(body,**args)
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during directed reissue')
    doc=decode(current.wire,8<<20);calls=doc['actual_source_calls'];bytes_=doc['actual_source_bytes']
    require(type(calls)is int and calls>=0 and type(bytes_)is int and bytes_>=0,'invalid actual directed source accounting')
    if current.wire!=wire:
        return DirectedCellObserverPreflight('directed_advisory_stale_or_altered',None,None,(),(),None,None,None,calls,bytes_,None,('exact_current_directed_advisory',*_MISSING),None)
    declarations,proofs,refs,model,rank,complete=_metadata(doc,proof,query,candidates,depths,engine,exact_anchors,max_reads)
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during directed proof validation')
    native=None
    if doc['status']!='numeric_cell_ranking_only'or not complete:
        status='directed_scope_partial'if doc['status'] in _RANKED else'directed_scope_refused'
        missing=('complete_current_directed_candidate_inventory_and_observed_facets',)
    else:
        try:status,native,missing=_receiver(receiver)
        except (ValueError,RuntimeError,TypeError,KeyError,IndexError,AttributeError)as e:status='native_receiver_refused';missing=(str(e),)
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during directed observer preflight')
    missing+=_MISSING;adv=sha256(current.wire).hexdigest()
    seal=sha256(encode(dict(version='goa.directed-cell-observer-preflight.v1',advisory=adv,status=status,
        native=None if native is None else asdict(native),missing=missing))).hexdigest()
    return DirectedCellObserverPreflight(status,adv,doc['status'],declarations,proofs,refs,model,rank,calls,bytes_,native,missing,seal)

"""Readout-neutral external calibrated interval-set proof and metadata checks."""
from dataclasses import dataclass,field,asdict
from hashlib import sha256
from math import isfinite
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from ..goa_orange_integration.calibrated_interval_advisory import (issue_calibrated_interval_advisory,
    issue_calibrated_progressive_advisory,FIXED_VERSION,PROGRESSIVE_VERSION,_base_policy)
from ..goa_orange_integration.current_contrastive_set import CurrentSetProof
from ..goa_orange_integration.interval_candidate_set import lift_candidate_set
from ..goa_orange_integration.candidate_set_calibration import apply_candidate_set
from ..goa_orange_integration.triangular_facet_wire import decode_triangle_wire,encode_triangle_wire
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from .observer import _external,_receiver,_COMMON_MISSING,IncomingReceiver,require,_sha
from .contrastive_observer import ContrastiveDeclaredQuery,ContrastiveModelObservation,_plans,_actual_declared,_proof_reference,_same_evidence
from .directed_cell_observer import _winners
from .progressive_directed_observer import _replay

@dataclass(frozen=True)
class CalibratedSetObservation:
    binding_sha:str
    calibration_identity_sha:str
    risk:tuple
    mode:str
    threshold:float|None
    groups:tuple
    order_rank:int
    residual_bindings:tuple
    residual_sources:tuple
    residual_source_refs:tuple
    exchangeability_verified:bool=field(default=False,init=False)

@dataclass(frozen=True)
class CalibratedIntervalRow:
    anchor:str
    identity:str
    status:str
    source_ref:int
    known_facets:tuple
    depths:tuple
    cell_sha:str|None
    lower:float|None
    upper:float|None
    box_lower:float|None
    box_upper:float|None
    exact_score:float|None

@dataclass(frozen=True)
class CalibratedIntervalObservation:
    status:str
    query_group:int
    query_source_ref:int|None
    rows:tuple
    numeric_inventory:tuple
    current_calibrated_projection:bool
    unresolved_declared_inventory:tuple
    possible:tuple
    guaranteed_numeric_inclusion:tuple
    exact_numeric_set:bool
    binding_sha:str|None
    held_binding_sha:str|None
    logical_bits:int
    cell_wire_bytes:int
    trace_sha:str|None
    trace_bytes:int
    rounds:int
    evaluations:int
    exact_local_scores:int
    exchangeability_verified:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class CalibratedIntervalObserverPreflight:
    status:str
    advisory_sha:str|None
    external_status:str|None
    external_declared:tuple
    external_proofs:tuple
    declared_plan_refs:object
    model:ContrastiveModelObservation|None
    calibration:CalibratedSetObservation|None
    ranking:CalibratedIntervalObservation|None
    external_source_calls:int
    external_source_bytes:int
    actual_source_engine:str|None
    native:IncomingReceiver|None
    missing:tuple
    diagnostic_binding_sha:str|None
    boundary:str='independent_current_calibrated_numeric_set_and_native_metadata_only'
    old_skill_current_positive:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    exchangeability_verified:bool=field(default=False,init=False)
    source_authenticated:bool=field(default=False,init=False)
    source_association_verified:bool=field(default=False,init=False)
    native_role_lease:None=field(default=None,init=False)
    actual_native_admission:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)
    physical_ticks_added:int=field(default=0,init=False)
    readout_changes:int=field(default=0,init=False)

_SETS=('bounded_numeric_candidate_set','exact_numeric_set_only','insufficient_groups_full_set')
_MISSING=(*_COMMON_MISSING,'calibration_exchangeability_not_verified','guaranteed_numeric_inclusion_is_not_factual_target_or_native_source')

def _metadata(doc,proof,query,candidates,query_group,policy,progressive):
    m0=proof.orientation;version=PROGRESSIVE_VERSION if progressive else FIXED_VERSION
    require(doc['version']==version and doc['namespace']==m0.namespace and doc['query_group']==query_group and
        doc['exchangeability_verified']is False and doc['factual_match_verified']is False,'invalid calibrated interval contract')
    require(encode(doc['policy'])==encode(policy),'calibrated interval declared policy mismatch')
    source_engine=doc['actual_source_engine']
    allowed=('pooled_round',)if progressive else(('pooled','exact_baseline_fallback')if policy['source_engine']=='pooled'else('separate_'+policy['calibration_engine'],))
    require(source_engine in allowed,'unexpected calibrated interval source engine')
    base,proofs=_external(doc);declarations=tuple(ContrastiveDeclaredQuery(q,tuple(r['labels']),r['provenance'])for q,r in zip(base,doc['declared_queries'],strict=True))
    refs=_plans(doc,declarations);used=set()
    require(len(refs.held_candidates)==len(candidates),'calibrated explicit held inventory mismatch')
    for given,decl in ((m0.fit,refs.fit),(m0.select,refs.selection),(proof.residual,refs.residual)):
        require(len(given)==len(decl),'calibrated omitted explicit paired observation')
        for p,(i,j,g)in zip(given,decl,strict=True):
            require(g==p.group,'calibrated interval group mismatch')
            _actual_declared(m0.specs[0],p.left,declarations[i]);_actual_declared(m0.specs[1],p.right,declarations[j])
    require(query_group not in {g for _,_,g in (*refs.fit,*refs.selection,*refs.residual)},'calibrated held group overlaps support')
    _actual_declared(m0.specs[0],query,declarations[refs.held_query])
    for req,i in zip(candidates,refs.held_candidates,strict=True):_actual_declared(m0.specs[1],req,declarations[i])
    projection=doc['projection'];valid=projection['proof_sha']==proof.binding_sha and _sha(projection['binding'])
    unresolved_inventory=tuple(r.anchor for r in candidates)if not valid or doc['status']=='unresolved_candidate_inventory'else ()
    require(projection['current_calibrated_projection']is valid and tuple(projection['unresolved_declared_inventory'])==unresolved_inventory,'calibrated unresolved inventory/availability mismatch')
    m=doc['model'];c=doc['calibration'];model=cal=None
    require((m is not None)==(c is not None)==valid,'calibrated current proof status mismatch')
    if valid:
        require((m['binding'],m['mode'],m['bytes'],m['selected_reg'],m['selection_mrr'],m['converged'])==
            (m0.binding_sha,m0.mode,m0.model.model_bytes,m0.model.regularization,m0.selection_mrr,m0.model.converged),'calibrated model mismatch')
        pairs=(*refs.fit,*refs.selection);require(len(m['support_refs'])==len(pairs)==len(m0.support),'incomplete calibrated model support')
        joined=[]
        for (u,v),(i,j,_),s in zip(m['support_refs'],pairs,m0.support,strict=True):
            a=_proof_reference(u,i,declarations,proofs,used,observed=True);b=_proof_reference(v,j,declarations,proofs,used,observed=True)
            require(_same_evidence(proofs[a],s[2])and _same_evidence(proofs[b],s[3]),'calibrated model actual support evidence mismatch')
            joined.append((a,b))
        model=ContrastiveModelObservation(m['binding'],m['mode'],m['bytes'],m['selected_reg'],m['selection_mrr'],m['converged'],tuple(joined))
        k=proof.calibration
        require(c['exchangeability_verified']is False and c['binding']==proof.binding_sha and c['calibration_identity']==k.identity_sha and
            tuple(c['risk'])==k.risk and c['mode']==k.mode and c['threshold']==k.threshold and c['rank']==k.order_rank and
            tuple(tuple(v)for v in c['groups'])==k.groups and c['group_count']==len(k.groups)and tuple(c['residual_bindings'])==proof.residual_bindings and
            tuple(tuple(v)for v in c['residual_sources'])==proof.residual_sources,'calibrated interval residual proof mismatch')
        n,d0=k.risk;order=((len(k.groups)+1)*(d0-n)+d0-1)//d0
        threshold=None if order>len(k.groups) else sorted(v for g,v in k.groups)[order-1]
        require(0<n<d0<=10000 and order==k.order_rank and threshold==k.threshold and
            len({g for g,v in k.groups})==len(k.groups)and all(isfinite(v)and v>=0 for g,v in k.groups)and
            all(_sha(v)for v in c['residual_bindings']),'independent residual order statistic mismatch')
        groups={}
        for i,j,g in refs.residual:groups.setdefault(g,[]).append(j)
        rr=c['residual_source_refs'];require(len(rr)==len(refs.residual)==len(proof.residual_evidence_refs)and len(groups)==len(k.groups),'incomplete calibrated residual proof')
        joined=[];seen_groups={};support_groups={pin[2]for _,_,p,q in m0.support for pin in (*p.pins,*q.pins)}
        for row,(i,j,g),original_refs,actual_groups in zip(rr,refs.residual,proof.residual_evidence_refs,proof.residual_sources,strict=True):
            expected=(i,*groups[g]);require(len(row)==len(expected),'incomplete calibrated residual candidate evidence')
            current=tuple(_proof_reference(p,d,declarations,proofs,used,observed=True)for p,d in zip(row,expected,strict=True))
            require(len(current)==len(original_refs)and all(_same_evidence(proofs[p],proof.residual_evidence[i])for p,i in zip(current,original_refs,strict=True)),'calibrated actual residual evidence mismatch')
            require(tuple(sorted({pin[2]for i in current for pin in proofs[i].pins}))==actual_groups,'calibrated actual witness group mismatch')
            for gr in actual_groups:
                require(gr not in support_groups and seen_groups.get(gr,g)==g,'calibrated residual source group overlaps independent partition')
                seen_groups[gr]=g
            joined.append(current)
        cal=CalibratedSetObservation(c['binding'],c['calibration_identity'],tuple(c['risk']),c['mode'],c['threshold'],tuple(tuple(v)for v in c['groups']),
            c['rank'],tuple(c['residual_bindings']),tuple(tuple(v)for v in c['residual_sources']),tuple(joined))
    else:
        require(projection['proof_sha']is None and projection['binding']is None and not projection['possible']and not projection['guaranteed_numeric_inclusion']and projection['exact_numeric_set']is False,
            'unqualified calibrated source claims numeric set')
    r=doc['ranking'];rows=[];cells=[];bits=wb=exact=rounds=evals=0;complete=True;held=None;trace_sha=None;trace_bytes=0;qs=None
    status=doc['status'];d=len(m0.specs[1].labels)
    if r is not None:
        qs=None if r['query_source']is None else _proof_reference(r['query_source'],refs.held_query,declarations,proofs,used)
        require(len(r['rows'])in (0,len(candidates)),'calibrated held inventory not complete')
        unresolved_no_cells=progressive and status=='unresolved_candidate_inventory'
        for i,(z,j)in enumerate(zip(r['rows'],refs.held_candidates)):
            q=declarations[j].query;require((z['anchor'],z['identity'])==(q.expected_anchor,q.expected_identity),'calibrated candidate identity mismatch')
            eligible=z['status']in ('numeric_interval_only','exact_numeric_score_only')
            if progressive:require(z['status']!='exact_numeric_score_only','unexpected exact local score in progressive set')
            sr=_proof_reference(z['source'],j,declarations,proofs,used,observed=eligible)
            require(type(z.get('known_facets'))is list,'missing calibrated known facet mask')
            known=tuple(z['known_facets']);depths=tuple(z['depths']);l,h=z['lower'],z['upper'];bl=z.get('box_lower');bh=z.get('box_upper');ex=z.get('exact_score');cellsha=None
            if eligible:
                require(len(known)==d and all(type(v)is bool for v in known),'invalid calibrated current known mask')
                complete=complete and all(known)
                if unresolved_no_cells:
                    require(not depths and z['cell']is None and l is None and h is None,'unresolved progressive relation claims cell')
                else:
                    require(len(depths)==d and all(type(v)is int and 0<=v<=16 and (k or v==0)for v,k in zip(depths,known,strict=True)),'calibrated actual depths mismatch')
                    if not progressive:
                        requested=policy['requested_depths'][i]
                        require(all(v==(w if k else 0)for v,w,k in zip(depths,requested,known,strict=True)),'calibrated fixed depth policy mismatch')
                    require(type(z['cell'])is str and len(z['cell'])<=65536,'bounded calibrated cell packet')
                    wire=bytes.fromhex(z['cell']);cell=decode_triangle_wire(wire,engine='vectorized')
                    require(wire.hex()==z['cell']and encode_triangle_wire(cell)==wire and cell.depths==depths,'invalid calibrated canonical cell')
                    cellsha=sha256(wire).hexdigest();bits+=cell.logical_bits;wb+=len(wire);cells.append(cell)
                    require(type(l)in (float,int)and type(h)in (float,int)and isfinite(l)and isfinite(h)and l<=h,'invalid calibrated interval')
                    if not progressive:
                        require(type(bl)in (float,int)and type(bh)in (float,int)and isfinite(bl)and isfinite(bh)and bl<=l<=h<=bh,'invalid calibrated box interval')
                        if z['status']=='exact_numeric_score_only':
                            require(z['anchor']in policy['exact_anchors']and all(known)and ex==l==h==bl==bh,'invalid calibrated exact readback policy');exact+=1
                        else:require(ex is None,'unrequested calibrated exact score')
            else:
                complete=False
                require(not depths and not known and z['cell']is None and all(v is None for v in (l,h,bl,bh,ex)),'refused calibrated candidate claims interval')
            rows.append(CalibratedIntervalRow(z['anchor'],z['identity'],z['status'],sr,known,depths,cellsha,l,h,bl,bh,ex))
        inventory=tuple(z.anchor for z in rows if z.status in ('numeric_interval_only','exact_numeric_score_only'))
        require((bits,wb)==(r['logical_bits'],r['cell_wire_bytes']),'calibrated cell accounting mismatch')
        if progressive:
            require(tuple(r['numeric_inventory'])==inventory,'calibrated progressive numeric inventory mismatch')
            text=r['round_wire'];require(type(text)is str and len(text)<=10*min(policy['budget_bits']//2,len(cells)*d*policy['max_depth']),'bounded calibrated progressive trace')
            trace=bytes.fromhex(text);require(trace.hex()==text,'noncanonical calibrated progressive trace')
            trace_sha=sha256(trace).hexdigest();trace_bytes=len(trace)
            if unresolved_no_cells:
                require(not cells and not trace and r['rounds']==r['evaluations']==0,'unresolved progressive candidate spent numeric quota')
            else:
                ds,cs,lb,rounds,evals=_replay(trace,inventory,engine='round',round_width=policy['round_width'],max_depth=policy['max_depth'],
                    budget_bits=policy['budget_bits'],known=tuple(z.known_facets for z in rows if z.anchor in inventory))
                require(tuple(c.depths for c in cells)==ds and tuple(c.codes for c in cells)==cs and lb==bits and
                    (rounds,evals)==(r['rounds'],r['evaluations']),'calibrated progressive trace replay mismatch')
        else:
            require(exact==r['exact_local_scores'],'calibrated fixed exact score accounting mismatch')
            if rows:
                require(qs is not None and proofs[qs].status=='observed','missing qualified fixed query')
                win,poss=_winners(rows);bw,_=_winners(rows,True)
                require((win,poss,bw)==(r['numeric_winner'],tuple(r['possible']),r['box_winner']),'calibrated fixed numeric rank mismatch')
                q=declarations[refs.held_query].query
                held=sha256(encode(dict(version='goa.current-directed-cell-rank.v2',model=m0.binding_sha,
                    query=(q.expected_anchor,q.expected_identity,q.query_sha),query_frame=proofs[qs].frame_sha,engine=policy['engine'],
                    requested_depths=policy['requested_depths'],exact_anchors=policy['exact_anchors'],
                    rows=tuple((z.anchor,z.identity,z.status,proofs[z.source_ref].frame_sha,proofs[z.source_ref].pins,proofs[z.source_ref].role,z.depths,z.known_facets,
                    z.cell_sha,z.lower,z.upper,z.box_lower,z.box_upper,z.exact_score)for z in rows),winner=win,possible=poss,box=bw))).hexdigest()
                require(held==r['binding'],'calibrated fixed rank binding mismatch')
                require((r['status']=='numeric_cell_ranking_only')==all(z.lower is not None for z in rows),'calibrated fixed rank status mismatch')
            else:require(r['binding']is None and r['numeric_winner']is None and r['box_winner']is None and not r['possible'],'unqualified fixed rank claims winner')
    else:inventory=()
    possible=tuple(projection['possible']);certain=tuple(projection['guaranteed_numeric_inclusion']);exset=projection['exact_numeric_set']
    require(type(exset)is bool and set(certain)<=set(possible),'calibrated set inclusion mismatch')
    if valid:
        require(qs is not None and proofs[qs].status=='observed'and len(rows)==len(candidates),'missing qualified calibrated held inventory')
        excluded_groups={pin[2]for _,_,p,q in m0.support for pin in (*p.pins,*q.pins)}|{g for rr in proof.residual_sources for g in rr}
        require(not excluded_groups&{p[2]for p in proofs[qs].pins},'calibrated held query overlaps support or residual witnesses')
        require(all(not excluded_groups&{p[2]for p in proofs[z.source_ref].pins}for z in rows if z.status in ('numeric_interval_only','exact_numeric_score_only')),
            'calibrated eligible candidate overlaps source witnesses')
        anchors=tuple(z.anchor for z in rows);lo=tuple(z.lower for z in rows);hi=tuple(z.upper for z in rows)
        # Reconstruct result from verified current intervals and independently
        # reissued third-group calibration, not caller subset or rank winner.
        lift=lift_candidate_set(proof.calibration,candidates=anchors,lower=lo,upper=hi)
        require((status,possible,certain,exset)==(lift.status,lift.possible,lift.guaranteed_numeric_inclusion,lift.exact_numeric_set),'calibrated interval set differs from current numerical inclusion')
        if any(z.lower is None for z in rows):
            require(possible==anchors and not certain and not exset and status=='unresolved_candidate_inventory','unresolved calibrated relation claims guaranteed inclusion')
        elif all(l==h for l,h in zip(lo,hi)):
            det=apply_candidate_set(proof.calibration,candidates=anchors,distances=lo)
            require(exset and possible==certain==det.candidates,'exact numeric set differs from exact calibrated score order')
        elif proof.calibration.mode=='rank'and proof.calibration.threshold is not None:
            k=int(proof.calibration.threshold)
            p=tuple(c for i,c in enumerate(anchors)if sum(h<lo[i] for j,h in enumerate(hi)if j!=i)<k)
            g=tuple(c for i,c in enumerate(anchors)if sum(l<hi[i] for j,l in enumerate(lo)if j!=i)<k)
            require((possible,certain)==(p,g),'independent integer rank interval membership mismatch')
        if progressive:
            q=declarations[refs.held_query].query
            common=dict(version='goa.current-progressive-interval-set.v1',cal=proof.binding_sha,group=query_group,query_frame=proofs[qs].frame_sha,
                query=(q.expected_anchor,q.expected_identity,q.query_sha),policy=policy['policy'],budget_bits=policy['budget_bits'],round_width=policy['round_width'],
                max_depth=policy['max_depth'],stop_when_converged=policy['stop_when_converged'])
            if status=='unresolved_candidate_inventory':
                common.update(rows=tuple((z.anchor,z.identity,z.status,proofs[z.source_ref].frame_sha,proofs[z.source_ref].pins,proofs[z.source_ref].role,z.known_facets)for z in rows),
                    inventory=inventory,possible=possible,guaranteed=certain,exact=exset)
            else:
                common.update(rows=tuple((z.anchor,z.identity,z.status,proofs[z.source_ref].frame_sha,proofs[z.source_ref].pins,proofs[z.source_ref].role,
                    z.known_facets,z.depths,z.cell_sha,z.lower,z.upper)for z in rows),inventory=inventory,trace_sha=trace_sha,logical=bits,wire_bytes=wb,
                    possible=possible,guaranteed=certain,exact=exset)
            expected=sha256(encode(common)).hexdigest()
        else:
            expected=sha256(encode(dict(version='goa.current-interval-set.v1',cal=proof.binding_sha,held=held,group=query_group,
                possible=possible,guaranteed_numeric_inclusion=certain,exact_numeric_set=exset))).hexdigest()
        require(projection['binding']==expected,'calibrated interval projection binding mismatch')
    require(used==set(range(len(proofs))),'unreferenced calibrated current source proof')
    return declarations,proofs,refs,model,cal,CalibratedIntervalObservation(status,query_group,qs,tuple(rows),inventory,valid,unresolved_inventory,possible,certain,exset,
        projection['binding'],held,bits,wb,trace_sha,trace_bytes,rounds,evals,exact),complete,valid

def _inspect(body,proof,query,candidates,query_group,wire,receiver,policy,args,progressive):
    require(type(body)is KnowledgeBody and type(receiver)is NKB2GeometryPort and type(proof)is CurrentSetProof,'explicit exact calibrated body/proof and stock receiver')
    require(type(wire)is bytes and 1<=len(wire)<=8<<20,'bounded calibrated interval wire')
    owner=body._owner;epoch=len(body._journal)
    issuer=issue_calibrated_progressive_advisory if progressive else issue_calibrated_interval_advisory
    current=issuer(body,proof=proof,query=query,candidates=candidates,query_group=query_group,**args)
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during calibrated interval reissue')
    doc=decode(current.wire,8<<20);calls=doc['actual_source_calls'];bytes_=doc['actual_source_bytes']
    require(type(calls)is int and calls>=0 and type(bytes_)is int and bytes_>=0,'invalid actual calibrated source accounting')
    if current.wire!=wire:
        return CalibratedIntervalObserverPreflight('calibrated_interval_advisory_stale_or_altered',None,None,(),(),None,None,None,None,calls,bytes_,None,None,('exact_current_calibrated_interval_advisory',*_MISSING),None)
    declarations,proofs,refs,model,cal,rank,complete,valid=_metadata(doc,proof,query,candidates,query_group,policy,progressive)
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during calibrated interval validation')
    native=None
    if not valid or doc['status']not in _SETS or not complete:
        status='calibrated_interval_scope_partial'if valid else'calibrated_interval_scope_refused'
        missing=('complete_current_calibrated_candidate_inventory_and_observed_facets',)
    else:
        try:status,native,missing=_receiver(receiver)
        except (ValueError,RuntimeError,TypeError,KeyError,IndexError,AttributeError)as e:status='native_receiver_refused';missing=(str(e),)
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during calibrated receiver preflight')
    missing+=_MISSING;adv=sha256(current.wire).hexdigest()
    seal=sha256(encode(dict(version='goa.calibrated-interval-observer.v1',advisory=adv,status=status,
        native=None if native is None else asdict(native),missing=missing))).hexdigest()
    return CalibratedIntervalObserverPreflight(status,adv,doc['status'],declarations,proofs,refs,model,cal,rank,calls,bytes_,
        doc['actual_source_engine'],native,missing,seal)

def inspect_current_calibrated_interval_observer(body,*,proof,query,candidates,query_group,depths,wire,receiver,engine='fast',source_engine='pooled',calibration_engine='union',exact_anchors=(),max_reads=4096):
    require(type(proof)is CurrentSetProof,'exact current calibrated interval proof')
    args=dict(depths=depths,engine=engine,source_engine=source_engine,calibration_engine=calibration_engine,exact_anchors=exact_anchors,max_reads=max_reads)
    policy=dict(_base_policy(proof,max_reads),engine=engine,source_engine=source_engine,calibration_engine=calibration_engine,requested_depths=depths,exact_anchors=exact_anchors)
    return _inspect(body,proof,query,candidates,query_group,wire,receiver,policy,args,False)

def inspect_current_calibrated_progressive_observer(body,*,proof,query,candidates,query_group,budget_bits,wire,receiver,policy='adaptive',round_width=8,max_depth=16,stop_when_converged=True,max_reads=4096):
    require(type(proof)is CurrentSetProof,'exact current calibrated progressive proof')
    args=dict(budget_bits=budget_bits,policy=policy,round_width=round_width,max_depth=max_depth,stop_when_converged=stop_when_converged,max_reads=max_reads)
    requested=dict(_base_policy(proof,max_reads),engine='round',source_engine='pooled',budget_bits=budget_bits,policy=policy,round_width=round_width,max_depth=max_depth,stop_when_converged=stop_when_converged)
    return _inspect(body,proof,query,candidates,query_group,wire,receiver,requested,args,True)

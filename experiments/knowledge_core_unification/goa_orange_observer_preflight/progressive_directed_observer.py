"""Read-only external G115 reissue + independent wire replay and stock metadata."""
from dataclasses import dataclass,field,asdict
from hashlib import sha256
from math import isfinite
import struct
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from ..goa_orange_integration.progressive_directed_advisory import issue_progressive_directed_advisory,VERSION,QUALIFIED
from ..goa_orange_integration.current_contrastive_atlas import ContrastiveAtlasProof
from ..goa_orange_integration.triangular_facet_wire import decode_triangle_wire,encode_triangle_wire
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from .observer import _external,_receiver,_COMMON_MISSING,IncomingReceiver,require
from .contrastive_observer import ContrastiveDeclaredQuery,ContrastiveModelObservation,_plans,_actual_declared,_proof_reference,_same_evidence

@dataclass(frozen=True)
class ProgressiveCellObservation:
    anchor:str
    identity:str
    status:str
    source_ref:int
    depths:tuple
    known_facets:tuple
    cell_sha:str|None
    lower:float|None
    upper:float|None

@dataclass(frozen=True)
class ProgressiveRankingObservation:
    status:str
    query_source_ref:int|None
    rows:tuple
    numeric_inventory:tuple
    numeric_winner:str|None
    possible:tuple
    binding_sha:str|None
    logical_bits:int
    cell_wire_bytes:int
    trace_sha:str
    trace_bytes:int
    evaluations:int
    rounds:int
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ProgressiveObserverPreflight:
    status:str
    advisory_sha:str|None
    external_status:str|None
    external_declared:tuple
    external_proofs:tuple
    declared_plan_refs:object
    model:ContrastiveModelObservation|None
    ranking:ProgressiveRankingObservation|None
    external_source_calls:int
    external_source_bytes:int
    native:IncomingReceiver|None
    missing:tuple
    diagnostic_binding_sha:str|None
    boundary:str='independent_current_progressive_geometry_hint_and_native_metadata_only'
    old_skill_current_positive:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    source_authenticated:bool=field(default=False,init=False)
    source_association_verified:bool=field(default=False,init=False)
    native_role_lease:None=field(default=None,init=False)
    actual_native_admission:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)
    physical_ticks_added:int=field(default=0,init=False)
    readout_changes:int=field(default=0,init=False)

_RANKED=('numeric_progressive_ranking_only','partial_numeric_progressive_ranking_only')
_MISSING=(*_COMMON_MISSING,'progressive_numeric_rank_is_not_native_identity_or_factual_source')

def _replay(trace,inventory,*,engine,round_width,max_depth,budget_bits,known):
    """Independent structural replay, not an independent fitted-policy oracle.
    The actual producer is reissued from source; this verifies disclosed
    child/refinement provenance, round constraints and exact final code.
    """
    n=len(inventory);d=len(known[0])if n else 0
    require(type(trace)is bytes and engine in ('round','step') and type(round_width)is int and 1<=round_width<=64 and type(max_depth)is int and 1<=max_depth<=16 and type(budget_bits)is int and budget_bits>=0 and len(known)==n and 0<=n<=256 and (not n or 1<=d<=64),'bounded progressive replay inventory')
    require(all(len(k)==d and all(type(v)is bool for v in k)for k in known),'explicit known facet masks')
    require(len(trace)<=5*min(budget_bits//2,n*d*max_depth),'bounded progressive refinement trace')
    depths=[[0]*d for _ in range(n)];codes=[[0]*d for _ in range(n)]
    steps=rounds=0;evaluations=n;i=0
    def add(c,f,k,child):
        nonlocal steps
        require(0<=c<n and 0<=f<d and known[c][f]and k==depths[c][f]+1 and k<=max_depth and 0<=child<=3,'invalid progressive refinement coordinate or unknown facet')
        depths[c][f]=k;codes[c][f]=codes[c][f]*4+child;steps+=1
        require(steps*2<=budget_bits,'progressive quota exceeded')
    while i<len(trace):
        if engine=='round':
            require(i+2<=len(trace),'truncated progressive round')
            count=struct.unpack_from('!H',trace,i)[0];i+=2
            require(1<=count<=round_width and i+2*count<=len(trace),'invalid progressive round width')
            seen=set();affected=set()
            for _ in range(count):
                word=struct.unpack_from('!H',trace,i)[0];i+=2
                c,f,child=word>>8,(word>>2)&63,word&3
                require(c<n and f<d and (c,f)not in seen,'duplicate or invalid progressive round coordinate')
                seen.add((c,f));affected.add(c);add(c,f,depths[c][f]+1,child)
            evaluations+=len(affected)
        else:
            require(engine=='step'and i+5<=len(trace),'truncated progressive step')
            c,f,k,child=struct.unpack_from('!HBBB',trace,i);i+=5;add(c,f,k,child);evaluations+=1
        rounds+=1
    return tuple(tuple(v)for v in depths),tuple(tuple(v)for v in codes),steps*2,rounds,evaluations

def _winners(rows):
    valid=[r for r in rows if r.lower is not None]
    if not valid:return None,tuple(r.anchor for r in rows)
    # G115 uses stable numeric inventory order for equal upper bounds.
    best=min(valid,key=lambda r:r.upper);bound=best.upper
    possible=tuple(r.anchor for r in rows if r.lower is None or r.lower<=bound)
    return (best.anchor if len(valid)==len(rows)and len(possible)==1 else None),possible

def _metadata(doc,proof,query,candidates,budget_bits,policy,engine,round_width,max_depth,stop_when_certified,max_reads):
    require(doc['version']==VERSION and doc['namespace']==proof.namespace and doc['factual_match_verified']is False,'invalid progressive advisory contract')
    expected_policy=dict(budget_bits=budget_bits,policy=policy,engine=engine,round_width=round_width,max_depth=max_depth,stop_when_certified=stop_when_certified,
        max_reads=max_reads,requested_model=proof.binding_sha,mode=proof.mode,regs=proof.regs,maxiter=proof.maxiter)
    require(encode(doc['policy'])==encode(expected_policy),'progressive declared policy mismatch')
    base,proofs=_external(doc);declarations=tuple(ContrastiveDeclaredQuery(q,tuple(r['labels']),r['provenance'])for q,r in zip(base,doc['declared_queries'],strict=True))
    refs=_plans(doc,declarations);used=set()
    require(not refs.residual and len(refs.held_candidates)==len(candidates),'progressive explicit candidate inventory mismatch')
    for given,decl in ((proof.fit,refs.fit),(proof.select,refs.selection)):
        require(len(given)==len(decl),'progressive omitted paired support')
        for p,(i,j,g)in zip(given,decl,strict=True):
            require(g==p.group,'progressive declared support group mismatch')
            _actual_declared(proof.specs[0],p.left,declarations[i]);_actual_declared(proof.specs[1],p.right,declarations[j])
    _actual_declared(proof.specs[0],query,declarations[refs.held_query])
    for r,i in zip(candidates,refs.held_candidates,strict=True):_actual_declared(proof.specs[1],r,declarations[i])
    m=doc['model'];model=None;status=doc['status']
    require((m is not None)==(status in QUALIFIED),'progressive current model status mismatch')
    if m is not None:
        require((m['binding'],m['mode'],m['bytes'],m['selected_reg'],m['selection_mrr'],m['converged'])==
            (proof.binding_sha,proof.mode,proof.model.model_bytes,proof.model.regularization,proof.selection_mrr,proof.model.converged),'progressive current model mismatch')
        pairs=(*refs.fit,*refs.selection);require(len(m['support_refs'])==len(pairs)==len(proof.support),'incomplete progressive model support')
        joined=[]
        for (u,v),(i,j,_),s in zip(m['support_refs'],pairs,proof.support,strict=True):
            a=_proof_reference(u,i,declarations,proofs,used,observed=True);b=_proof_reference(v,j,declarations,proofs,used,observed=True)
            require(_same_evidence(proofs[a],s[2])and _same_evidence(proofs[b],s[3]),'progressive model current evidence mismatch')
            joined.append((a,b))
        model=ContrastiveModelObservation(m['binding'],m['mode'],m['bytes'],m['selected_reg'],m['selection_mrr'],m['converged'],tuple(joined))
    r=doc['ranking'];require(r['status']==status and r['factual_match_verified']is False,'progressive ranking status mismatch')
    qs=None if r['query_source']is None else _proof_reference(r['query_source'],refs.held_query,declarations,proofs,used)
    require(len(r['rows'])==(len(candidates)if status in _RANKED else 0),'progressive returned row inventory mismatch')
    rows=[];cells=[];bits=wb=0;complete=True;d=len(proof.specs[1].labels)
    for z,i in zip(r['rows'],refs.held_candidates):
        q=declarations[i].query;require((z['anchor'],z['identity'])==(q.expected_anchor,q.expected_identity),'progressive candidate identity mismatch')
        valid=z['status']=='numeric_interval_only'
        s=_proof_reference(z['source'],i,declarations,proofs,used,observed=valid)
        require(type(z.get('known_facets'))is list,'missing or invalid progressive known mask')
        actual=tuple(z['depths']);known=tuple(z['known_facets']);cell_sha=None
        l,h=z['lower'],z['upper']
        if valid:
            require(len(actual)==len(known)==d and all(type(k)is int and type(obs)is bool and 0<=k<=max_depth and (obs or k==0)for k,obs in zip(actual,known,strict=True)),'progressive depth/known-facet mismatch')
            require(type(z['cell'])is str and len(z['cell'])<=65536,'bounded progressive cell packet')
            wire=bytes.fromhex(z['cell']);cell=decode_triangle_wire(wire,engine='vectorized')
            require(encode_triangle_wire(cell)==wire and z['cell']==wire.hex()and cell.depths==actual,'invalid canonical progressive cell packet')
            cell_sha=sha256(wire).hexdigest();bits+=cell.logical_bits;wb+=len(wire);cells.append(cell)
            require(type(l)in (float,int)and type(h)in (float,int)and isfinite(l)and isfinite(h)and l<=h,'invalid progressive interval')
            complete=complete and all(known)
        else:
            require(not actual and not known and z['cell']is None and l is None and h is None,'refused candidate has progressive certificate')
            complete=False
        rows.append(ProgressiveCellObservation(z['anchor'],z['identity'],z['status'],s,actual,known,cell_sha,l,h))
    inventory=tuple(z.anchor for z in rows if z.lower is not None)
    require(tuple(r['numeric_inventory'])==inventory and len(inventory)==len(cells),'altered progressive numeric inventory order')
    max_hex=10*min(budget_bits//2,len(cells)*d*max_depth)
    require(type(r['refinement_records'])is str and len(r['refinement_records'])<=max_hex,'bounded progressive wire')
    trace=bytes.fromhex(r['refinement_records']);require(trace.hex()==r['refinement_records'],'noncanonical progressive wire')
    ds,cs,lb,rounds,evals=_replay(trace,inventory,engine=engine,round_width=round_width,max_depth=max_depth,budget_bits=budget_bits,
        known=tuple(z.known_facets for z in rows if z.lower is not None))
    require(tuple(c.depths for c in cells)==ds and tuple(c.codes for c in cells)==cs,'progressive replay differs from final cell')
    require((bits,wb,rounds,evals)==(r['logical_bits'],r['cell_wire_bytes'],r['rounds'],r['evaluations'])and lb==bits,'progressive trace/count accounting mismatch')
    trace_sha=sha256(trace).hexdigest()
    if status in _RANKED:
        require(qs is not None and proofs[qs].status=='observed'and model is not None,'missing qualified progressive query')
        winner,possible=_winners(rows)
        require((winner,possible)==(r['numeric_winner'],tuple(r['possible'])),'progressive numerical winner mismatch')
        q=declarations[refs.held_query].query
        expected=sha256(encode(dict(version='goa.current-progressive-directed-rank.v2',model=proof.binding_sha,
            query=(q.expected_anchor,q.expected_identity,q.query_sha),query_frame=proofs[qs].frame_sha,budget_bits=budget_bits,policy=policy,engine=engine,
            round_width=round_width,max_depth=max_depth,stop_when_certified=stop_when_certified,
            rows=tuple((z.anchor,z.identity,z.status,proofs[z.source_ref].frame_sha,proofs[z.source_ref].pins,proofs[z.source_ref].role,z.depths,z.known_facets,
                z.cell_sha,z.lower,z.upper)for z in rows),inventory=inventory,trace_sha=trace_sha,logical=bits,wire_bytes=wb,winner=winner,possible=possible))).hexdigest()
        require(r['binding']==expected,'progressive rank binding differs from exact current source references')
        require((status=='numeric_progressive_ranking_only')==all(z.lower is not None for z in rows),'progressive partial status mismatch')
    else:
        require(r['binding']is None and r['numeric_winner']is None and not r['possible'],'unqualified progressive rank claims winner')
    require(used==set(range(len(proofs))),'unreferenced progressive source proof')
    return declarations,proofs,refs,model,ProgressiveRankingObservation(status,qs,tuple(rows),inventory,r['numeric_winner'],tuple(r['possible']),
        r['binding'],bits,wb,trace_sha,len(trace),evals,rounds),complete

def inspect_current_progressive_observer(body,*,proof,query,candidates,budget_bits,wire,receiver,policy='adaptive',engine='round',round_width=8,max_depth=16,stop_when_certified=True,max_reads=4096):
    require(type(body)is KnowledgeBody and type(receiver)is NKB2GeometryPort and type(proof)is ContrastiveAtlasProof,'explicit exact external body/model and stock receiver')
    require(type(wire)is bytes and 1<=len(wire)<=8<<20,'bounded progressive advisory wire')
    owner=body._owner;epoch=len(body._journal)
    args=dict(proof=proof,query=query,candidates=candidates,budget_bits=budget_bits,policy=policy,engine=engine,round_width=round_width,
        max_depth=max_depth,stop_when_certified=stop_when_certified,max_reads=max_reads)
    current=issue_progressive_directed_advisory(body,**args)
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during progressive reissue')
    doc=decode(current.wire,8<<20);calls=doc['actual_source_calls'];bytes_=doc['actual_source_bytes']
    require(type(calls)is int and calls>=0 and type(bytes_)is int and bytes_>=0,'invalid actual progressive source accounting')
    if current.wire!=wire:
        return ProgressiveObserverPreflight('progressive_advisory_stale_or_altered',None,None,(),(),None,None,None,calls,bytes_,None,('exact_current_progressive_advisory',*_MISSING),None)
    declarations,proofs,refs,model,rank,complete=_metadata(doc,proof,query,candidates,budget_bits,policy,engine,round_width,max_depth,stop_when_certified,max_reads)
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during progressive proof validation')
    native=None
    if doc['status']!='numeric_progressive_ranking_only'or not complete:
        status='progressive_scope_partial'if doc['status']in _RANKED else'progressive_scope_refused'
        missing=('complete_current_progressive_candidate_inventory_and_observed_facets',)
    else:
        try:status,native,missing=_receiver(receiver)
        except (ValueError,RuntimeError,TypeError,KeyError,IndexError,AttributeError)as e:status='native_receiver_refused';missing=(str(e),)
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during progressive observer preflight')
    missing+=_MISSING;adv=sha256(current.wire).hexdigest()
    seal=sha256(encode(dict(version='goa.progressive-directed-observer-preflight.v1',advisory=adv,status=status,
        native=None if native is None else asdict(native),missing=missing))).hexdigest()
    return ProgressiveObserverPreflight(status,adv,doc['status'],declarations,proofs,refs,model,rank,calls,bytes_,native,missing,seal)

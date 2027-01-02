"""G51: bounded additional reading of explicit independent relation blocks.

A product chart is an explicitly declared family of HKB directional packets.
The initial block is read for every candidate, and every query block is read.
Unread candidate blocks remain entire product-simplex domains, not current
knowledge. Best-first refinement requests further exact packets; it can
stop only on a strict interval separation of an all-read candidate, or an
explicit total HKB-read budget. No graph traversal, no semantic completion,
no source assertion for unread packets and no native execution.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..goa_orange.cross_space import RegionSpec,Receipt
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,encode
from .observed_facet_bounds import FacetRequest,facet_bounds

@dataclass(frozen=True)
class RoleBlock:
    spec:RegionSpec
    query:FacetRequest
    candidates:tuple
    weights:tuple

@dataclass(frozen=True)
class BlockEvidence:
    block:str
    status:str
    frame_sha:str
    pins:tuple
    role:tuple

@dataclass(frozen=True)
class RoleCandidate:
    anchor:str
    identity:str
    lower:float
    upper:float
    evidence:tuple
    unread:tuple
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class RoleRefinement:
    status:str
    rows:tuple=()
    possible:tuple=()
    separated_candidate:str|None=None
    query_evidence:tuple=()
    refusals:tuple=()
    read_order:tuple=()
    hkb_calls:int=0
    hkb_inspected:int=0
    total_inventory_packets:int=0
    recipe_sha:str=""
    receipt_bytes:int=0
    numeric_matrix_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)

def _field(frame,receipt,request,labels,block,meta=None):
    if meta is None:packet_sha,frame_sha,role=receipt.key,sha256(frame.wire()).hexdigest(),receipt.roles
    else:packet_sha,frame_sha,_,role=meta
    proof=BlockEvidence(block,frame.status,frame_sha,frame.pins,role)
    if frame.query_sha!=packet_sha:return None,'invalid_frame_query',proof
    if frame.status!='observed':return None,frame.status,proof
    if (frame.anchor,frame.identity)!=(request.anchor,request.identity):return None,'wrong_anchor_or_identity',proof
    out=np.full((len(labels),3),np.nan)
    claims={x[0]:x[1:]for x in frame.facets}
    for i,k in enumerate(labels):
        if k not in claims:continue
        status,value,_=claims[k]
        if status=='conflict':return None,'conflicting_facet',proof
        if status=='observed':out[i]=value
        elif status!='insufficient_evidence':return None,'unknown_facet_status',proof
    return out,None,proof

def refine_roles(body,*,namespace,blocks,budget,policy='best_first',engine='reference'):
    """All calls including query/base qualification count toward budget.
    Fixed-order control reads the same explicit inventory under same budget.
    Full budget in fixed mode is the strong current full-product baseline.
    The initial base block is caller-declared, never selected on held truth.
    Caller must serialize the current owner against writers for this call.
    """
    if engine not in ('reference','prepared'):raise ValueError('explicit known numerical engine required')
    prepared=engine=='prepared'
    if type(body)is not KnowledgeBody or type(blocks)is not tuple or not 1<=len(blocks)<=8 or any(type(b)is not RoleBlock or type(b.spec)is not RegionSpec for b in blocks):
        raise ValueError('bounded typed relation blocks required')
    if len({b.spec.key for b in blocks})!=len(blocks)or policy not in ('best_first','fixed','candidate_fixed','base_order'):
        raise ValueError('unique region keys and known read policy required')
    B=len(blocks);N=len(blocks[0].candidates)
    if not 1<=N<=256 or B*(N+1)>4096:raise ValueError('bounded candidate inventory')
    if any(type(b.candidates)is not tuple or len(b.candidates)!=N for b in blocks):raise ValueError('same explicit anchor inventory')
    if type(budget)is not int or not 1<=budget<=4096:raise ValueError('explicit total current-read budget')
    expect={};canonical={};request={};cells={};keys=None;query_identity=None;volume=0
    parsed={};hashes={};roles={}
    def parse(p):
        if not prepared:
            q=Query.parse(p);return q,q.wire()
        if p not in parsed:
            q=Query.parse(p);parsed[p]=(q,q.wire())
        return parsed[p]
    def packet_hash(p):
        if not prepared:return sha256(p).hexdigest()
        if p not in hashes:hashes[p]=sha256(p).hexdigest()
        return hashes[p]
    for j,b in enumerate(blocks):
        if any(type(r)is not FacetRequest or type(r.anchor)is not str or not r.anchor or type(r.identity)is not str or not r.identity or type(r.packet)is not bytes for r in (b.query,*b.candidates)):
            raise ValueError('typed current query and candidate expectations')
        ww=np.asarray(b.weights,dtype=np.float64)
        if ww.shape!=(len(b.spec.labels),) or not np.isfinite(ww).all() or (ww<=0).any() or (ww>1e6).any():raise ValueError('positive fixed block weights')
        pairs=tuple((r.anchor,r.identity)for r in b.candidates)
        if len({k for k,_ in pairs})!=N:raise ValueError('unique candidate anchors')
        qi=(b.query.anchor,b.query.identity)
        if keys is not None and (pairs!=keys or qi!=query_identity):raise ValueError('candidate/query anchor order differs across blocks')
        keys,query_identity=pairs,qi
        volume+=sum(len(p)for p in b.spec.packets)
        if volume>16<<20:raise ValueError('scope packet byte cap')
        scope={parse(p)[1]for p in b.spec.packets};role=None
        for i,r in enumerate((b.query,*b.candidates)):
            q,p=parse(r.packet)
            if p not in scope or len(q.orientations)!=1 or q.uncertain or (q.scope,q.context,q.time)!=(b.spec.scope,b.spec.context,b.spec.time):raise ValueError('wrong bounded role context')
            o=q.orientations[0];rr=(o.predicate,o.from_role,o.to_role)
            if role is not None and role!=rr:raise ValueError('inconsistent directional role within block')
            role=rr;current=(r.anchor,r.identity)
            if prepared:roles[p]=(q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role)
            if p in expect and expect[p]!=current:raise ValueError('contradictory canonical expectation')
            expect[p]=current;canonical[j,i]=p;request[j,i]=r;cells.setdefault(p,[]).append((j,i))
    recipe=sha256(encode(dict(version='goa.role-refinement.v1',namespace=namespace,blocks=[dict(key=b.spec.key,scope=b.spec.scope,context=b.spec.context,time=b.spec.time,labels=b.spec.labels,weights=tuple(map(float,b.weights)),requests=[(request[j,i].anchor,request[j,i].identity,packet_hash(canonical[j,i]))for i in range(N+1)])for j,b in enumerate(blocks)]))).hexdigest()
    mandatory={canonical[j,0]for j in range(B)}|{canonical[0,i]for i in range(1,N+1)}
    if budget<len(mandatory) or budget>len(expect):raise ValueError('budget must cover current query and base; no surplus inventory')
    if body._owner.namespace!=namespace:return RoleRefinement('foreign_namespace',total_inventory_packets=len(expect),recipe_sha=recipe)
    cache={};metadata={};order=[];seen=set();counts=np.zeros(N,dtype=np.int32);proofs={};refusals=[];eligible=np.ones(N,bool);matrix_bytes=0
    def read(j,i):
        p=canonical[j,i]
        if p not in cache:
            if len(cache)>=budget:return False
            cache[p]=Receipt(p,body.read(p))
            if prepared:
                raw=cache[p].frame.wire();metadata[p]=(packet_hash(p),sha256(raw).hexdigest(),len(raw),roles[p])
            order.append((blocks[j].spec.key,request[j,i].anchor,packet_hash(p)if prepared else cache[p].key))
        return True
    def resolve(j,i):
        r=cache[canonical[j,i]];b=blocks[j]
        return _field(r.frame,r,request[j,i],b.spec.labels,b.spec.key,metadata.get(canonical[j,i]))
    def finish(status,rows=(),possible=(),winner=None,query_evidence=()):
        return RoleRefinement(status,rows,possible,winner,query_evidence,tuple(refusals),tuple(order),len(cache),sum(r.frame.inspected for r in cache.values()),len(expect),recipe,sum(len(p)+(metadata[p][2]if prepared else len(r.frame.wire()))for p,r in cache.items()),matrix_bytes)
    qvalues=[];qe=[]
    for j in range(B):
        assert read(j,0)
        x,reason,proof=resolve(j,0);qe.append(proof)
        if reason is not None:
            refusals.append((query_identity[0],blocks[j].spec.key,reason,proof.frame_sha))
            return finish('unqualified_query',query_evidence=tuple(qe))
        qvalues.append(x)
    low=np.zeros((N,B));high=np.empty((N,B));matrix_bytes=low.nbytes+high.nbytes
    plans=[]
    if prepared:
        from .prepared_facet_metric import PreparedFacetMetric
        plans=[PreparedFacetMetric(x,b.weights)for x,b in zip(qvalues,blocks,strict=True)]
    def score(j,x):
        return plans[j].evaluate(x)if prepared else facet_bounds(qvalues[j],x,weights=blocks[j].weights)
    for j,b in enumerate(blocks):
        _,h,_=score(j,np.full((1,len(b.spec.labels),3),np.nan))
        high[:,j]=h[0]
    def consume_packets(packets):
        pending={}
        for p in packets:
            for j,i in cells[p]:
                if i==0 or (j,i)in seen:continue
                seen.add((j,i));counts[i-1]+=1;x,reason,proof=resolve(j,i);proofs[j,i]=proof
                if reason is not None:
                    eligible[i-1]=False;refusals.append((keys[i-1][0],blocks[j].spec.key,reason,proof.frame_sha))
                else:pending.setdefault(j,[]).append((i-1,x))
        # Batch each block's numerical work. Fixed/full is not handicapped
        # by a Python scalar score loop; lazy updates only newly read rows.
        for j,rows in pending.items():
            idx=np.array([i for i,_ in rows]);xx=np.stack([x for _,x in rows])
            l,h,_=score(j,xx)
            low[idx,j]=l;high[idx,j]=h
    for i in range(1,N+1):assert read(0,i)
    consume_packets(tuple(cache))
    def state():
        l=low.sum(-1);h=high.sum(-1);complete=counts==B if prepared else np.array([all((j,i+1)in seen for j in range(B))for i in range(N)])
        valid=np.flatnonzero(eligible);done=np.flatnonzero(complete&eligible)
        best=None
        if len(done):
            best=int(min(done,key=lambda i:(h[i],keys[i][0])))
            if not all(h[best]<l[i]for i in valid if i!=best):best=None
        return l,h,complete,valid,done,best
    if policy!='best_first':
        if policy=='fixed':planned=((j,i)for j in range(1,B)for i in range(1,N+1))
        else:
            ids=range(N)if policy=='candidate_fixed'else sorted(range(N),key=lambda i:(low[i,0],keys[i][0]))
            planned=((j,i+1)for i in ids for j in range(1,B))
        for j,i in planned:
            if (j,i)not in seen:read(j,i)
        consume_packets(tuple(cache))
    else:
        while len(cache)<budget:
            l,h,complete,valid,done,best=state()
            if best is not None and not refusals:break
            incumbent=min((h[i]for i in done),default=np.inf)
            todo=[int(i)for i in valid if not complete[i] and l[i]<=incumbent]
            if not todo:break
            i=min(todo,key=lambda z:(l[z],keys[z][0]))
            j=min((j for j in range(B)if(j,i+1)not in seen),key=lambda j:(-(high[i,j]-low[i,j]),j))
            if not read(j,i+1):break
            consume_packets((canonical[j,i+1],))
    l,h,complete,valid,done,best=state();best_upper=min((h[i]for i in valid),default=np.inf)
    possible=tuple(keys[i][0]for i in sorted(valid,key=lambda i:(l[i],keys[i][0]))if l[i]<=best_upper)
    rows=tuple(RoleCandidate(*keys[i],float(l[i]),float(h[i]),tuple(proofs[j,i+1]for j in range(B)if(j,i+1)in seen),tuple(blocks[j].spec.key for j in range(B)if(j,i+1)not in seen))for i in sorted(valid,key=lambda i:(l[i],keys[i][0])))
    winner=keys[best][0]if best is not None and not refusals else None
    status='partial_scope'if refusals else ('separated_all_roles_read'if len(cache)==len(expect)else 'separated_with_unread_roles')if winner else 'ambiguous_geometry'
    return finish(status,rows,possible,winner,tuple(qe))

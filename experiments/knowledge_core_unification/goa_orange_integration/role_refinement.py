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
from .observed_facet_bounds import FacetRequest,facet_bounds,_bounded_name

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
    pairwise_method:str='not_requested'
    pairwise_proofs:tuple=()
    pairwise_comparisons:int=0
    pairwise_value_bytes:int=0
    pairwise_engine:str='not_requested'
    pairwise_cache_bytes:int=0
    pairwise_reused:int=0
    pairwise_ceiling_bytes:int=0
    pairwise_ceiling_skipped:int=0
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

def refine_roles(body,*,namespace,blocks,budget,policy='best_first',engine='reference',shared_query=False,star_byte_cap=1<<20,star_comparison_cap=4096,star_engine='fresh',star_ceiling=False):
    """All calls including query/base qualification count toward budget.
    Fixed-order control reads the same explicit inventory under same budget.
    Full budget in fixed mode is the strong current full-product baseline.
    The initial base block is caller-declared, never selected on held truth.
    Caller must serialize the current owner against writers for this call.
    """
    plan=_prepare_role_plan(body,namespace=namespace,blocks=blocks,budget=budget,policy=policy,engine=engine,shared_query=shared_query,star_byte_cap=star_byte_cap,star_comparison_cap=star_comparison_cap,star_engine=star_engine,star_ceiling=star_ceiling)
    return _run_role_plan(body,plan)

def _prepare_role_plan(body,*,namespace,blocks,budget,policy='best_first',engine='reference',shared_query=False,star_byte_cap=1<<20,star_comparison_cap=4096,star_engine='fresh',star_ceiling=False,batch_parse=None,batch_hash=None,batch_roles=None):
    """Private, no source I/O. Validates an entire explicit logical request."""
    if type(shared_query)is not bool or type(star_ceiling)is not bool:raise ValueError('explicit shared-query/ceiling flags required')
    if star_engine not in ('fresh','incremental'):raise ValueError('known star computation engine required')
    if type(star_byte_cap)is not int or not 0<=star_byte_cap<=4<<20 or type(star_comparison_cap)is not int or not 0<=star_comparison_cap<=65536:raise ValueError('bounded star memory/work budget required')
    if engine not in ('reference','prepared'):raise ValueError('explicit known numerical engine required')
    prepared=engine=='prepared'
    if type(body)is not KnowledgeBody or type(blocks)is not tuple or not 1<=len(blocks)<=8 or any(type(b)is not RoleBlock or type(b.spec)is not RegionSpec for b in blocks):
        raise ValueError('bounded typed relation blocks required')
    if len({b.spec.key for b in blocks})!=len(blocks)or policy not in ('best_first','fixed','candidate_fixed','base_order'):
        raise ValueError('unique region keys and known read policy required')
    _bounded_name(namespace)
    if type(blocks[0].candidates)is not tuple:raise ValueError('explicit candidate tuple required')
    B=len(blocks);N=len(blocks[0].candidates)
    if not 1<=N<=256 or B*(N+1)>4096:raise ValueError('bounded candidate inventory')
    if any(type(b.candidates)is not tuple or len(b.candidates)!=N for b in blocks):raise ValueError('same explicit anchor inventory')
    # Raw caller request bytes are a separate bound from RegionSpec's
    # declared inventory. Whitespace aliases canonicalize identically but
    # still consume parse/cache memory; refuse the entire input before any
    # parsing or HKB read, including the prepared engine.
    all_requests=tuple(r for b in blocks for r in (b.query,*b.candidates))
    if any(type(r)is not FacetRequest or type(r.anchor)is not str or not r.anchor or type(r.identity)is not str or not r.identity or type(r.packet)is not bytes for r in all_requests):
        raise ValueError('typed current query and candidate expectations')
    for r in all_requests:_bounded_name(r.anchor);_bounded_name(r.identity)
    if sum(len(r.packet)for r in all_requests)>16<<20:raise ValueError('raw request packet byte cap')
    if sum(len(p)for b in blocks for p in b.spec.packets)>16<<20:raise ValueError('scope packet byte cap')
    if type(budget)is not int or not 1<=budget<=4096:raise ValueError('explicit total current-read budget')
    expect={};canonical={};request={};cells={};keys=None;query_identity=None;volume=0
    coalesced=batch_parse is not None
    # Pure packet metadata only, privately allocated by the batch. All
    # distinct raw aliases still parse separately; every plan still checks
    # its own typed expectation and scope before any source access.
    parsed={}if batch_parse is None else batch_parse
    hashes={}if batch_hash is None else batch_hash
    roles={}if batch_roles is None else batch_roles
    def parse(p):
        if not prepared and not coalesced:
            q=Query.parse(p);return q,q.wire()
        if p not in parsed:
            q=Query.parse(p);parsed[p]=(q,q.wire())
        return parsed[p]
    def packet_hash(p):
        if not prepared and not coalesced:return sha256(p).hexdigest()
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
            if prepared or coalesced:
                exact_role=(q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role)
                if p in roles and roles[p]!=exact_role:raise ValueError('canonical packet role mismatch')
                roles[p]=exact_role
            if p in expect and expect[p]!=current:raise ValueError('contradictory canonical expectation')
            expect[p]=current;canonical[j,i]=p;request[j,i]=r;cells.setdefault(p,[]).append((j,i))
    recipe=sha256(encode(dict(version='goa.role-refinement.v1',namespace=namespace,blocks=[dict(key=b.spec.key,scope=b.spec.scope,context=b.spec.context,time=b.spec.time,labels=b.spec.labels,weights=tuple(map(float,b.weights)),requests=[(request[j,i].anchor,request[j,i].identity,packet_hash(canonical[j,i]))for i in range(N+1)])for j,b in enumerate(blocks)]))).hexdigest()
    mandatory={canonical[j,0]for j in range(B)}|{canonical[0,i]for i in range(1,N+1)}
    if budget<len(mandatory) or budget>len(expect):raise ValueError('budget must cover current query and base; no surplus inventory')
    return _RolePlan(namespace,blocks,budget,policy,engine,shared_query,star_byte_cap,star_comparison_cap,star_engine,star_ceiling,B,N,expect,canonical,request,cells,keys,query_identity,roles,hashes,recipe)

@dataclass(frozen=True)
class _RolePlan:
    namespace:str
    blocks:tuple
    budget:int
    policy:str
    engine:str
    shared_query:bool
    star_byte_cap:int
    star_comparison_cap:int
    star_engine:str
    star_ceiling:bool
    B:int
    N:int
    expect:dict
    canonical:dict
    request:dict
    cells:dict
    keys:tuple
    query_identity:tuple
    roles:dict
    hashes:dict
    recipe:str


def _run_role_plan(body,plan,*,shared_frames=None,shared_metadata=None):
    # Shared frames is allocated internally by the bounded batch wrapper,
    # never exposed by the public single-plan interface. Same live owner,
    # one caller-serialized call; no detached source result is accepted.
    namespace,blocks,budget,policy,engine,shared_query,star_byte_cap,star_comparison_cap,star_engine,star_ceiling=(plan.namespace,plan.blocks,plan.budget,plan.policy,plan.engine,plan.shared_query,plan.star_byte_cap,plan.star_comparison_cap,plan.star_engine,plan.star_ceiling)
    B,N,expect,canonical,request,cells,keys,query_identity,roles,hashes,recipe=(plan.B,plan.N,plan.expect,plan.canonical,plan.request,plan.cells,plan.keys,plan.query_identity,plan.roles,plan.hashes,plan.recipe)
    prepared=engine=='prepared'
    coalesced=shared_metadata is not None
    def packet_hash(p):
        if not prepared and not coalesced:return sha256(p).hexdigest()
        if p not in hashes:hashes[p]=sha256(p).hexdigest()
        return hashes[p]
    if body._owner.namespace!=namespace:return RoleRefinement('foreign_namespace',total_inventory_packets=len(expect),recipe_sha=recipe)
    cache={};metadata={};order=[];seen=set();counts=np.zeros(N,dtype=np.int32);proofs={};refusals=[];eligible=np.ones(N,bool);matrix_bytes=0;star_proofs=();star_count=0;star_bytes=0;star_cache_bytes=0;star_reused=0;ceiling_bytes=0;ceiling_skipped=0;active_star_engine='not_requested'if not shared_query else 'not_needed';star_method='not_needed'if shared_query else 'not_requested'
    def read(j,i):
        p=canonical[j,i]
        if p not in cache:
            if len(cache)>=budget:return False
            if shared_frames is None:cache[p]=Receipt(p,body.read(p))
            else:
                if p not in shared_frames:shared_frames[p]=Receipt(p,body.read(p))
                cache[p]=shared_frames[p]
            if coalesced:
                if p not in shared_metadata:
                    raw=cache[p].frame.wire()
                    shared_metadata[p]=(packet_hash(p),sha256(raw).hexdigest(),len(raw),roles[p])
                if shared_metadata[p][3]!=roles[p]:raise ValueError('canonical frame role mismatch')
                metadata[p]=shared_metadata[p]
            elif prepared:
                raw=cache[p].frame.wire();metadata[p]=(packet_hash(p),sha256(raw).hexdigest(),len(raw),roles[p])
            order.append((blocks[j].spec.key,request[j,i].anchor,packet_hash(p)if prepared or coalesced else cache[p].key))
        return True
    def resolve(j,i):
        r=cache[canonical[j,i]];b=blocks[j]
        return _field(r.frame,r,request[j,i],b.spec.labels,b.spec.key,metadata.get(canonical[j,i]))
    def finish(status,rows=(),possible=(),winner=None,query_evidence=()):
        return RoleRefinement(status,rows,possible,winner,query_evidence,tuple(refusals),tuple(order),len(cache),sum(r.frame.inspected for r in cache.values()),len(expect),recipe,sum(len(p)+(metadata[p][2]if prepared or coalesced else len(r.frame.wire()))for p,r in cache.items()),matrix_bytes,star_method,star_proofs,star_count,star_bytes,active_star_engine,star_cache_bytes,star_reused,ceiling_bytes,ceiling_skipped)
    qvalues=[];qe=[]
    for j in range(B):
        assert read(j,0)
        x,reason,proof=resolve(j,0);qe.append(proof)
        if reason is not None:
            refusals.append((query_identity[0],blocks[j].spec.key,reason,proof.frame_sha))
            return finish('unqualified_query',query_evidence=tuple(qe))
        qvalues.append(x)
    low=np.zeros((N,B));high=np.empty((N,B));matrix_bytes=low.nbytes+high.nbytes
    star_enabled=shared_query and any(np.isnan(x).any()for x in qvalues)
    required=N*sum(len(b.spec.labels)for b in blocks)*3*8
    if star_enabled and required>star_byte_cap:star_enabled=False;star_method='shared_query_value_cap'
    values=[np.full((N,len(b.spec.labels),3),np.nan)for b in blocks]if star_enabled else []
    star_bytes=sum(x.nbytes for x in values)
    if star_enabled:star_method='shared_query_star_unseparated';active_star_engine=star_engine
    potential=None;query_missing=[];block_weights=[];ceiling_margin=0.
    if star_enabled and star_ceiling and required+N*8<=star_byte_cap:
        potential=np.zeros(N,dtype=np.float64);ceiling_bytes=potential.nbytes
        query_missing=[np.isnan(x).all(-1)for x in qvalues]
        block_weights=[np.asarray(b.weights,dtype=np.float64)for b in blocks]
        # Independent h-l can include two outward facet pads, shared star
        # adds one. 4e-8 times total weight conservatively covers their
        # difference and the finite row/role-sum arithmetic.
        ceiling_margin=4e-8*sum(float(w.sum())for w in block_weights)
    star_cache=None;star_cached_read=None;star_incumbent=None
    if star_enabled and star_engine=='incremental':
        needed=N*B*(np.dtype(np.float64).itemsize+np.dtype(bool).itemsize)
        if required+ceiling_bytes+needed<=star_byte_cap:
            star_cache=np.full((N,B),np.nan);star_cached_read=np.zeros((N,B),bool);star_cache_bytes=star_cache.nbytes+star_cached_read.nbytes
        else:active_star_engine='fresh_value_cap_fallback'
    last_star=None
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
                else:
                    if star_enabled:values[j][i-1]=x
                    pending.setdefault(j,[]).append((i-1,x))
        # Batch each block's numerical work. Fixed/full is not handicapped
        # by a Python scalar score loop; lazy updates only newly read rows.
        for j,rows in pending.items():
            idx=np.array([i for i,_ in rows]);xx=np.stack([x for _,x in rows])
            l,h,_=score(j,xx)
            low[idx,j]=l;high[idx,j]=h
            if potential is not None:
                from .star_improvement_ceiling import observed_ceiling
                potential[idx]+=observed_ceiling(query_missing[j],xx,block_weights[j])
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
    def star_state(l,h,valid,done,best,*,final=False):
        nonlocal star_count,star_proofs,star_method,last_star,star_incumbent,star_reused,ceiling_skipped
        # One complete incumbent, smallest independent upper. All its
        # verified current role frames already exist. Only ambiguous rivals
        # need shared-query geometry; independent exclusions remain valid.
        if not star_enabled or best is not None or not len(done)or refusals:return best,set()
        from .shared_query_star import upper_star
        i=int(min(done,key=lambda k:(h[k],keys[k][0])))
        key=(len(seen),i,tuple(map(int,valid)))
        if last_star is not None and last_star[0]==key:return last_star[1],last_star[2]
        rival=[int(k)for k in valid if k!=i]
        ambiguous=[k for k in rival if l[k]<=h[i]]
        u={k:float(h[i]-l[k])for k in rival if k not in ambiguous}
        if potential is not None and ambiguous:
            # Nonnegative independent upper remains an admissible bound
            # for skipped rivals. No geometric dominance proof is supplied.
            skipped=[k for k in ambiguous if h[i]-l[k]>potential[k]+ceiling_margin]
            if skipped:
                u.update((k,float(h[i]-l[k]))for k in skipped)
                excluded=set(skipped);ambiguous=[k for k in ambiguous if k not in excluded]
                ceiling_skipped+=len(skipped)*B
        if ambiguous:
            # Reserve one final complete-incumbent star even if early
            # advisory scheduling exhausted its allocation. A finite work
            # cap must not be consumed by redundant intermediate checks.
            limit=star_comparison_cap if final else max(0,star_comparison_cap-(N-1)*B)
            changed=None
            if star_cache is not None:
                if star_incumbent!=i:
                    star_cache.fill(np.nan);star_cached_read.fill(False);star_incumbent=i
                # A candidate role can only transition from unread to one
                # actual frame within this serialized call. The complete
                # incumbent and query never change. Cache just these exact
                # numeric upper terms; reset when the incumbent changes.
                changed=[]
                for j in range(B):
                    changed.append([k for k in ambiguous if not np.isfinite(star_cache[k,j])or star_cached_read[k,j]!=((j,k+1)in seen)])
                cost=sum(map(len,changed))
            else:cost=len(ambiguous)*B
            if star_count+cost>limit:
                star_method='shared_query_work_cap'
                return best,set()
            accum=np.zeros(len(ambiguous))
            for j,b in enumerate(blocks):
                if star_cache is None:
                    accum+=upper_star(qvalues[j],values[j][i],values[j][ambiguous],weights=b.weights)
                else:
                    idx=changed[j]
                    if idx:
                        star_cache[idx,j]=upper_star(qvalues[j],values[j][i],values[j][idx],weights=b.weights)
                        star_cached_read[idx,j]=[(j,k+1)in seen for k in idx]
                    # Deterministic fixed block summation even when some
                    # terms reused, others newly computed.
                    accum+=star_cache[ambiguous,j]
            star_count+=cost;star_reused+=len(ambiguous)*B-cost
            u.update(zip(ambiguous,map(float,accum),strict=True))
        dominated={k for k in rival if u[k]<0}
        if len(dominated)==len(rival):
            star_proofs=tuple((keys[i][0],keys[k][0],u[k])for k in sorted(rival,key=lambda k:keys[k][0]))
            star_method='shared_query_star'
            last_star=(key,i,dominated)
            return i,dominated
        last_star=(key,best,dominated)
        return best,dominated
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
            best,dominated=star_state(l,h,valid,done,best)
            if best is not None and not refusals:break
            incumbent=min((h[i]for i in done),default=np.inf)
            todo=[int(i)for i in valid if not complete[i] and l[i]<=incumbent and i not in dominated]
            if not todo:break
            i=min(todo,key=lambda z:(l[z],keys[z][0]))
            j=min((j for j in range(B)if(j,i+1)not in seen),key=lambda j:(-(high[i,j]-low[i,j]),j))
            if not read(j,i+1):break
            consume_packets((canonical[j,i+1],))
    l,h,complete,valid,done,best=state();best,_=star_state(l,h,valid,done,best,final=True);best_upper=min((h[i]for i in valid),default=np.inf)
    possible=tuple(keys[i][0]for i in sorted(valid,key=lambda i:(l[i],keys[i][0]))if l[i]<=best_upper)
    rows=tuple(RoleCandidate(*keys[i],float(l[i]),float(h[i]),tuple(proofs[j,i+1]for j in range(B)if(j,i+1)in seen),tuple(blocks[j].spec.key for j in range(B)if(j,i+1)not in seen))for i in sorted(valid,key=lambda i:(l[i],keys[i][0])))
    winner=keys[best][0]if best is not None and not refusals else None
    if winner is not None and star_method=='shared_query_star':possible=(winner,)
    status='partial_scope'if refusals else ('separated_all_roles_read'if len(cache)==len(expect)else 'separated_with_unread_roles')if winner else 'ambiguous_geometry'
    return finish(status,rows,possible,winner,tuple(qe))

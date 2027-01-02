"""Current explicit paired chart contrastive geometry (no target authority)."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import Query,encode
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from .current_facet_scope import _CurrentFacetScope,_CurrentFramePool
from .current_fpe_alignment import FPEAnchorPair
from .contrastive_orientation import ContrastiveOrientation,dataset,fit_contrastive

@dataclass(frozen=True)
class ContrastiveAtlasProof:
    namespace:str
    specs:tuple
    fit:tuple
    select:tuple
    mode:str
    regs:tuple
    maxiter:int
    support:tuple
    normalization:tuple
    model:ContrastiveOrientation
    selection_mrr:float
    binding_sha:str
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ContrastiveAtlasFit:
    status:str
    proof:ContrastiveAtlasProof|None
    source_calls:int
    source_bytes:int
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ContrastiveRow:
    anchor:str
    identity:str
    status:str
    distance:float|None
    source:object

@dataclass(frozen=True)
class ContrastiveRanking:
    status:str
    query:object
    rows:tuple
    numeric_order:tuple
    identity_matches:tuple
    binding_sha:str|None
    source_calls:int
    source_bytes:int
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def _role(r):
    o=Query.parse(r.packet).orientations[0];return o.predicate,o.from_role,o.to_role

def _preflight(body,namespace,specs,fit,select,mode,regs,maxiter,max_reads):
    if type(specs)is not tuple or len(specs)!=2 or any(type(s)is not RegionSpec for s in specs)or specs[0].key==specs[1].key or (specs[0].scope,specs[0].time)!=(specs[1].scope,specs[1].time)or len(specs[0].labels)!=len(specs[1].labels):
        raise ValueError('explicit compatible typed local charts')
    if mode not in ('raw_diagonal','cross_diagonal','cross_full')or(mode=='cross_full' and 2*len(specs[0].labels)>32):raise ValueError('bounded real directed orientation mode')
    if type(fit)is not tuple or type(select)is not tuple or not fit or not select or len(fit)+len(select)>128 or type(regs)is not tuple or not 1<=len(regs)<=8 or any(type(v)not in (int,float)or not np.isfinite(v)or not 1e-6<=v<=10 for v in regs)or len(set(regs))!=len(regs)or type(maxiter)is not int or not 1<=maxiter<=256:
        raise ValueError('bounded FIT/model selection policy')
    rows=(*fit,*select)
    if any(type(p)is not FPEAnchorPair or type(p.group)is not int or not 0<=p.group<2**31 for p in rows):raise ValueError('typed explicit paired observations')
    if any((p.left.anchor,p.left.identity)!=(p.right.anchor,p.right.identity)for p in rows)or len({p.left.anchor for p in rows})!=len(rows)or len({p.left.identity for p in rows})!=len(rows):
        raise ValueError('paired distinct shared observed endpoint inventory')
    a={p.group for p in fit};b={p.group for p in select}
    if a&b or len(a)<4 or len(b)<2 or any(not 2<=sum(p.group==g for p in rows)<=16 for g in a|b):
        raise ValueError('declared disjoint groups with explicit competing endpoints')
    if sum(len(r.packet)for p in rows for r in (p.left,p.right))+sum(len(pk)for s in specs for pk in s.packets)>16<<20:raise ValueError('aggregate explicit contrastive inventory cap')
    scopes=tuple(_CurrentFacetScope(body,namespace,s,(),tuple(getattr(p,k)for p in rows),max_reads)for s,k in zip(specs,('left','right')))
    return rows,scopes,{pk for s in scopes for pk in s.packets.values()}

def _standard(x,g):
    w=np.array([1/np.count_nonzero(g==i)for i in g]);w/=w.sum();m=w@x;s=np.sqrt(w@(x-m)**2)
    return m,np.maximum(s,1e-8)

def _mrr(model,x,y,g,source,target):
    v=[]
    for group in sorted(set(g)):
        ids=np.flatnonzero(g==group);dist=model.score(x[ids],y[ids],source_view=source,target_view=target)
        v.append(np.mean(1./np.sum(dist<=np.diag(dist)[:,None],axis=1)))
    return float(np.mean(v))

def fit_current_contrastive(body,*,namespace,specs,fit,select,mode='cross_diagonal',regs=(.001,.01,.1,1.),maxiter=96,max_reads=4096):
    rows,scopes,declared=_preflight(body,namespace,specs,fit,select,mode,regs,maxiter,max_reads)
    if len(declared)>max_reads:return ContrastiveAtlasFit('insufficient_read_budget',None,0,0)
    if any(s.status!='ready'for s in scopes):return ContrastiveAtlasFit(next(s.status for s in scopes if s.status!='ready'),None,0,0)
    pool=_CurrentFramePool(body,namespace,declared)
    try:
        scopes=tuple(_CurrentFacetScope(body,namespace,s,(),tuple(getattr(p,k)for p in rows),max_reads,pool)for s,k in zip(specs,('left','right')))
        def out(status,proof=None):return ContrastiveAtlasFit(status,proof,pool.source_calls,pool.source_bytes)
        status,prepared=_collect_orientation_support(rows,scopes,fit)
        if prepared is None:return out(status)
        proof=_derive_orientation(namespace,specs,fit,select,mode,regs,maxiter,prepared)
        pool.guard();return out('candidate_orientation_only',proof)
    finally:pool.close()

def _prepare_rank(body,proof,query,candidates,max_reads):
    if type(proof)is not ContrastiveAtlasProof or type(candidates)is not tuple or not 1<=len(candidates)<=256:raise ValueError('bounded current ranking request')
    r=proof
    paired,_,declared=_preflight(body,r.namespace,r.specs,r.fit,r.select,r.mode,r.regs,r.maxiter,max_reads)
    scopes=(_CurrentFacetScope(body,r.namespace,r.specs[0],(),(query,),max_reads),_CurrentFacetScope(body,r.namespace,r.specs[1],(),candidates,max_reads))
    if _role(query)!=_role(r.fit[0].left)or _role(candidates[0])!=_role(r.fit[0].right):raise ValueError('query or target role changed')
    anchors={p.left.anchor for p in paired};ids={p.left.identity for p in paired}
    if any(p.anchor in anchors or p.identity in ids for p in (query,*candidates)):raise ValueError('ranking overlaps model support endpoints')
    if sum(len(pk)for pk in declared)+sum(len(p.packet)for p in (query,*candidates))+sum(len(pk)for s in r.specs for pk in s.packets)>16<<20:raise ValueError('aggregate ranking read cap')
    declared|={pk for s in scopes for pk in s.packets.values()}
    return scopes,declared

def _fit_proof(body,r,max_reads):
    return fit_current_contrastive(body,namespace=r.namespace,specs=r.specs,fit=r.fit,select=r.select,mode=r.mode,regs=r.regs,maxiter=r.maxiter,max_reads=max_reads)

def rank_current_contrastive(body,*,proof,query,candidates,max_reads=4096):
    scopes,declared=_prepare_rank(body,proof,query,candidates,max_reads)
    r=proof
    if len(declared)>max_reads:return ContrastiveRanking('insufficient_read_budget',None,(),(),(),None,0,0)
    if any(s.status!='ready'for s in scopes):return ContrastiveRanking(next(s.status for s in scopes if s.status!='ready'),None,(),(),(),None,0,0)
    pool=_CurrentFramePool(body,r.namespace,declared)
    try:
        actual=_fit_proof(body,r,max_reads)
        pool.guard()
        if actual.proof!=r:return ContrastiveRanking('stale_or_unqualified_model',None,(),(),(),None,actual.source_calls,actual.source_bytes)
        return _rank_from_current(body,r,query,candidates,max_reads,pool,actual)
    finally:pool.close()

def _rank_from_current(body,r,query,candidates,max_reads,pool,actual):
    source_scope=_CurrentFacetScope(body,r.namespace,r.specs[0],(),(query,),max_reads,pool)
    target_scope=_CurrentFacetScope(body,r.namespace,r.specs[1],(),candidates,max_reads,pool)
    return _rank_from_scopes(r,query,candidates,source_scope,target_scope,pool,actual)

def _rank_from_scopes(r,query,candidates,ss,ts,pool,fit):
    """Same G102 numeric row construction, explicit per-plan touched packets."""
    visited=[]
    def out(status,query_source=None,rows=(),order=(),matches=(),binding=None):
        keys=set(visited)
        # Frames and actual serialized bytes retained only by this private pool.
        size=sum(len(pk)+pool.frames[pk][2]for _,pk in keys)
        return ContrastiveRanking(status,query_source,rows,order,matches,binding,fit.source_calls+len(keys),fit.source_bytes+size)
    support_groups={pin[2]for _,_,p,q in r.support for pin in (*p.pins,*q.pins)}
    p,why,px=ss.current(query);visited.append((0,ss.packets[query]))
    if why is not None or not np.isfinite(p).all():return out('unqualified_query',px)
    if support_groups&{pin[2]for pin in px.pins}:return out('query_witness_group_overlap',px)
    xm,xs,ym,ys=map(np.asarray,r.normalization);x=((p@_SIMPLEX).ravel()-xm)/xs
    rows=[];values=[];indexes=[]
    for candidate in candidates:
        q,why,py=ts.current(candidate);visited.append((1,ts.packets[candidate]))
        status=why or 'numeric_candidate'
        if why is None:
            if not np.isfinite(q).all():status='missing_candidate_facet'
            elif support_groups&{pin[2]for pin in py.pins}:status='candidate_witness_group_overlap'
        if status=='numeric_candidate':
            values.append(((q@_SIMPLEX).ravel()-ym)/ys);indexes.append(len(rows))
        rows.append(ContrastiveRow(candidate.anchor,candidate.identity,status,None,py))
    if values:
        d=r.model.score(x[None,:],np.stack(values),source_view=r.specs[0].key,target_view=r.specs[1].key)[0]
        for i,v in zip(indexes,d,strict=True):
            z=rows[i];rows[i]=ContrastiveRow(z.anchor,z.identity,z.status,float(v),z.source)
    order=tuple(z.anchor for z in sorted((z for z in rows if z.distance is not None),key=lambda z:(z.distance,z.anchor)))
    matches=tuple(z.anchor for z in rows if z.status=='numeric_candidate' and z.identity==query.identity)
    bind=sha256(encode(dict(version='goa.current-contrastive-ranking.v1',model=r.binding_sha,query=ss.ref_wire(query),query_frame=px.frame_sha,
        rows=tuple((z.anchor,z.identity,z.status,z.distance,z.source.frame_sha,z.source.pins,z.source.role)for z in rows),order=order,identity_matches=matches))).hexdigest()
    pool.guard()
    return out('numeric_ranking_only'if len(order)==len(rows)else'partial_numeric_ranking_only',px,tuple(rows),order,matches,bind)



def _collect_orientation_support(rows,scopes,fit):
    support=[];xs=[];ys=[];seen={}
    for p in rows:
        x,why,px=scopes[0].current(p.left);y,why2,py=scopes[1].current(p.right)
        if why is not None or why2 is not None or not np.isfinite(x).all()or not np.isfinite(y).all():return 'unqualified_support',None
        for pin in (*px.pins,*py.pins):
            gid=pin[2]
            if gid in seen and seen[gid]!=p.group:return 'dependent_declared_groups',None
            seen[gid]=p.group
        xs.append((x@_SIMPLEX).ravel());ys.append((y@_SIMPLEX).ravel())
        support.append((scopes[0].ref_wire(p.left),scopes[1].ref_wire(p.right),px,py))
    X,Y=np.stack(xs),np.stack(ys);g=np.asarray([p.group for p in rows]);n=len(fit);gfit=g[:n]
    xm,xs=_standard(X[:n],gfit);ym,ys=_standard(Y[:n],gfit);X=(X-xm)/xs;Y=(Y-ym)/ys
    norm=tuple(tuple(map(float,v))for v in (xm,xs,ym,ys))
    return 'ready',(tuple(support),X,Y,g,n,gfit,norm)


def _derive_orientation(namespace,specs,fit,select,mode,regs,maxiter,collected):
    support,X,Y,g,n,gfit,norm=collected
    prepared=dataset(X[:n],Y[:n],gfit,mode);options=[]
    for reg in regs:
        model=fit_contrastive(X[:n],Y[:n],gfit,mode=mode,source_view=specs[0].key,target_view=specs[1].key,reg=reg,maxiter=maxiter,_prepared=prepared)
        score=_mrr(model,X[n:],Y[n:],g[n:],specs[0].key,specs[1].key);options.append((score,reg,model))
    score,reg,model=max(options,key=lambda z:(z[0],z[1]))
    digest=sha256(encode(dict(version='goa.current-contrastive-atlas.v1',namespace=namespace,charts=tuple((s.key,s.scope,s.context,s.time,s.labels)for s in specs),mode=mode,regs=regs,maxiter=maxiter,
        groups=tuple(map(int,g)),support=tuple((l,r,px.frame_sha,py.frame_sha,px.pins,py.pins,px.role,py.role)for l,r,px,py in support),
        normalization=norm,parameters=model.coefficients,selected_reg=reg,selection_mrr=score,converged=model.converged,steps=model.steps))).hexdigest()
    proof=ContrastiveAtlasProof(namespace,specs,fit,select,mode,regs,maxiter,tuple(support),norm,model,score,digest)
    return proof

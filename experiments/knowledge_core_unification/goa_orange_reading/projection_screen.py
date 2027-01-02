"""R18: certified source-only learned *contractive* low-rank native screen.

The actual stored FP32 basis B is certified ||B||_2 <= 1, not assumed exactly
orthonormal because an eigensolver reported orthogonal eigenvectors. Therefore
I-B^T B is PSD. The exact real dot residual obeys Cauchy-Schwarz in this PSD
form. Explicit transform, projected dot, original native dot and division
roundoff bounds permit only conservative upper pruning; final native scoring
and source qualification are unchanged.
"""
from __future__ import annotations
from dataclasses import dataclass
import weakref
import numpy as np
from .role_screen import PreparedRoleSession,role_bounds,slice_role,_gamma,_frozen_typed
from .multi_screen import _upper_norm64
from .reading import LocalResonance,ReadCounts,ReadResult,_cos,_ordered
from .slab import authorized_runs,run_weights
from ziwago.memory.native_knowledge_core import ROLES,PAIRS,integer,number,frozen

U32=float(np.finfo(np.float32).eps)/2
U64=float(np.finfo(np.float64).eps)/2
TINY32=float(np.finfo(np.float32).tiny)
BASIS_METADATA_BYTES=32 # numerical certificate reservation per block

def gram_operator_upper(basis):
    """Outward spectral upper bound via symmetric exact Gram row sums.

    B entries are actual FP32 values (exact in FP64). For each Gram dot,
    absolute FP64 error <= gamma_(2D+4) * row norm upper products. Max exact
    absolute row sum bounds the spectral norm of symmetric B B^T. No
    eigenvalue estimate is accepted as its own proof.
    """
    b=np.asarray(basis)
    if b.dtype!=np.float32 or b.ndim!=2 or not (1<=b.shape[0]<=b.shape[1]<=512)or not np.isfinite(b).all():raise ValueError('unsupported CPU FP32 basis')
    m,d=b.shape;v=b.astype(np.float64);row=_upper_norm64(v);g=v@v.T
    err=(_gamma(2*d+4,U64)+8*U64)*row[:,None]*row[None,:]
    rows=np.sum(np.abs(g)+err,axis=1)
    upper=float(np.nextafter(np.max(rows)*(1.+_gamma(2*m+4,U64)+16*U64),np.inf))
    if not np.isfinite(upper):raise ValueError('nonfinite Gram certificate')
    return upper

def contract_basis(basis):
    """Shrink and RECHECK actual rounded stored basis; fail closed."""
    b=np.ascontiguousarray(basis,dtype=np.float32)
    for _ in range(5):
        ub=gram_operator_upper(b)
        if ub<=1.:
            bf=float(_upper_norm64(b.ravel()))
            return frozen(b),ub,bf
        # Additional downward FP32 safety margin; not the proof. Only the
        # recomputed actual Gram upper bound admits the resulting basis.
        s=float(np.nextafter(1./np.sqrt(ub),0.))*(1.-16*U32)
        b=np.ascontiguousarray(b.astype(np.float64)*s,dtype=np.float32)
    raise ValueError('actual rounded PCA basis is not a certified contraction')

def source_basis(source,rank):
    """Uncentered source-energy eigenvectors, no labels/held queries."""
    x=np.asarray(source)
    if x.dtype!=np.float32 or x.ndim!=2 or type(rank)is not int or not (len(x)>0 and 1<=rank<=x.shape[1]<=512)or not np.isfinite(x).all():raise ValueError('unsupported source-only projection')
    _upper_norm64(x) # refuse unsupported magnitude before covariance
    v=x.astype(np.float64);cov=v.T@v
    if not np.isfinite(cov).all():raise ValueError('unsafe source covariance')
    e,u=np.linalg.eigh(cov)
    if not np.isfinite(e).all()or not np.isfinite(u).all():raise ValueError('nonfinite source eigenspace')
    b=u[:,-rank:][:,::-1].T.copy()
    # Deterministic sign convention, not a basis-quality assumption.
    piv=np.argmax(np.abs(b),axis=1);sign=np.where(b[np.arange(rank),piv]<0.,-1.,1.);b*=sign[:,None]
    return contract_basis(b.astype(np.float32))

def projection_error(d,m,frob,norm_upper):
    # Component dot bound, summed in L2 using the outward Frobenius norm.
    # Absolute underflow allowance covers each multiply/add independently.
    e=_gamma(2*d+4,U32)*frob*norm_upper+4.*(2*d+4)*TINY32*np.sqrt(float(m))
    return np.nextafter(e*(1.+32*U64),np.inf)

def residual_upper(projected,norm_upper,err):
    """Upper bound sqrt(||p||² - ||Bp||²), valid for certified contraction."""
    v=np.asarray(projected,dtype=np.float64);m=v.shape[-1]
    measured=np.linalg.norm(v,axis=-1)
    lower=np.maximum(0.,np.nextafter(measured*(1.-_gamma(2*m+4,U64))-err,-np.inf))
    p2=np.nextafter(norm_upper*norm_upper,np.inf);a2=np.maximum(0.,np.nextafter(lower*lower,-np.inf))
    energy=np.nextafter(p2-a2,np.inf)
    if np.any(~np.isfinite(energy))or np.any(energy<0.):raise ValueError('invalid residual energy certificate')
    return np.nextafter(np.sqrt(energy),np.inf)

@dataclass(frozen=True,eq=False)
class ProjectedBlock:
    index:int
    basis:np.ndarray
    gram_upper:float
    frob_upper:float
    matrix:np.ndarray
    norm32:np.ndarray
    norm64:np.ndarray
    residual64:np.ndarray
    @property
    def width(self):return self.basis.shape[1]
    @property
    def rank(self):return self.basis.shape[0]
    @property
    def basis_bytes(self):return self.basis.nbytes+BASIS_METADATA_BYTES
    @property
    def array_bytes(self):return sum(x.nbytes for x in (self.matrix,self.norm32,self.norm64,self.residual64))
    @property
    def logical_bytes(self):return self.basis_bytes+self.array_bytes

def pack_projection(index,source,rank):
    src=np.asarray(source)
    b,ub,frob=source_basis(src,rank);norm64=_upper_norm64(src)
    norm32=np.asarray([np.linalg.norm(x)for x in src],dtype=np.float32)
    a=src@b.T
    if a.dtype!=np.float32 or not np.isfinite(a).all()or not np.isfinite(norm32).all():raise ValueError('unsupported source projection arithmetic')
    err=projection_error(b.shape[1],b.shape[0],frob,norm64);res=residual_upper(a,norm64,err)
    return ProjectedBlock(index,b,ub,frob,frozen(a),frozen(norm32),_frozen_typed(norm64,np.float64),_frozen_typed(res,np.float64))

def sliced_projection(b,a,e):
    return ProjectedBlock(b.index,b.basis,b.gram_upper,b.frob_upper,b.matrix[a:e],b.norm32[a:e],b.norm64[a:e],b.residual64[a:e])

@dataclass(frozen=True,eq=False)
class _ProjectedQuery:
    query:np.ndarray
    basis:np.ndarray
    index:int
    norm32:object
    norm64:float
    coeff:np.ndarray|None=None
    error:float=0.
    residual:float=0.

def _projected_upper(block,q,context=None):
    """Certified upper cosine around exact original native FP32 score."""
    q=np.asarray(q);d=q.size;m=block.rank
    if q.dtype!=np.float32 or q.ndim!=1 or d!=block.width or not 1<=d<=512 or not np.isfinite(block.gram_upper)or not 0.<=block.gram_upper<=1. or not np.isfinite(block.frob_upper)or block.frob_upper<0.:raise ValueError('invalid source projection/query certificate')
    built=int(context is None)
    if context is None:
        n64=float(_upper_norm64(q));context=_ProjectedQuery(q,block.basis,block.index,np.linalg.norm(q),n64)
    elif context.query is not q or context.basis is not block.basis or context.index!=block.index:
        raise ValueError('projection query scope mismatch')
    den32=block.norm32*context.norm32
    if not np.isfinite(den32).all():raise ValueError('unsafe stock norm product')
    valid=den32>1e-12;rows=len(valid)
    if not valid.any():return np.zeros(rows),0.,block.norm32.nbytes,0,context,built,0
    gathered=int(context.coeff is None)
    if gathered:
        b=block.basis@q
        if b.dtype!=np.float32 or not np.isfinite(b).all():raise ValueError('unsupported query transform arithmetic')
        e=float(projection_error(d,m,block.frob_upper,context.norm64));r=float(residual_upper(b,context.norm64,e))
        context=_ProjectedQuery(q,block.basis,block.index,context.norm32,context.norm64,b,e,r)
    raw=block.matrix@context.coeff
    if raw.dtype!=np.float32 or not np.isfinite(raw).all():raise ValueError('unsupported projected dot arithmetic')
    pn=block.norm64;qn=context.norm64
    ep=projection_error(d,m,block.frob_upper,pn);eq=context.error
    pa=np.nextafter(pn+ep,np.inf);qa=float(np.nextafter(qn+eq,np.inf))
    prod=pn*qn;projected_prod=pa*qa
    if np.any(prod>1e30)or np.any(~np.isfinite(projected_prod)):raise ValueError('unsafe projected norm product')
    # Exact dot residual from PSD I-B^T B. Transform errors account for
    # stored coefficients rather than exact Bp/Bq. Both original stock and
    # projected FP32 dot errors are bounded independently.
    radius=np.nextafter(block.residual64*context.residual,np.inf)
    error=radius+ep*qn+pa*eq+_gamma(2*d+4,U32)*prod+_gamma(2*m+4,U32)*projected_prod+4.*(2*d+2*m+8)*TINY32
    error=np.nextafter(error*(1.+64*U64)+64*U64*(prod+projected_prod),np.inf)
    den=np.where(valid,den32.astype(np.float64),1.);center=raw.astype(np.float64)/den;e=error/den
    upper=np.where(valid,np.nextafter(center+e+U32*(np.abs(center)+e)+64*U64*(np.abs(center)+e+1.),np.inf),0.)
    if not np.isfinite(upper).all():raise ValueError('unsafe projected upper cosine')
    return np.clip(upper,-1.,1.),float(np.max(np.where(valid,radius/den,0.),initial=0.)),block.array_bytes+gathered*block.basis_bytes,1,context,built,gathered

def projected_upper(block,q):
    return _projected_upper(block,q)[:4]

def allocate_ranks(widths,n,cap):
    """Budget-only proportional allocation, no learned rank or HELD choice."""
    widths=tuple(widths)
    if not widths or any(type(d)is not int or not 1<=d<=512 for d in widths):raise ValueError('unsupported projected block widths')
    integer(n,1);integer(cap,1)
    fixed=len(widths)*(20*n+BASIS_METADATA_BYTES);costs=tuple(4*(n+d)for d in widths);ranks=[1]*len(widths);used=fixed+sum(costs)
    if used>cap:raise MemoryError('budget cannot retain all projected blocks and certificate')
    while True:
        candidates=[i for i,d in enumerate(widths)if ranks[i]<d and used+costs[i]<=cap]
        if not candidates:break
        i=min(candidates,key=lambda i:(ranks[i]/widths[i],i));ranks[i]+=1;used+=costs[i]
    return tuple(ranks),used

@dataclass(frozen=True,eq=False)
class ProjectionView:
    active:tuple
    block_ids:tuple
    project_roles:bool
    zones:tuple
    revision:int
    owner:object
    preparation_source_sha:str
    pages:tuple
    offsets:tuple
    blocks:tuple[ProjectedBlock,...]
    ranks:tuple
    logical_bytes:int
    build_source_bytes:int

@dataclass(frozen=True)
class ProjectionStats:
    prepared_bytes:int
    build_source_bytes:int
    local_matrix_bytes_read:int
    basis_bytes_read:int
    query_projection_bytes:int
    query_context_builds:int
    query_transform_calls:int
    matrix_calls:int
    pages_screened:int
    pages_exact_roles:int
    pages_fully_scored:int
    max_residual_radius:float
    candidate_upper_bytes:int
    promotion_bytes_total:int
    promotion_peak_bytes:int

@dataclass(frozen=True,eq=False)
class ProjectionRead:
    receipt:ReadResult
    stats:ProjectionStats

class ProjectionScreenSession(PreparedRoleSession):
    """Source-only learned basis screen, exact native source ranking."""
    def __init__(self,bank,*,max_prepared_bytes):
        super().__init__(bank,max_prepared_bytes=max_prepared_bytes);self._projections=weakref.WeakSet()
    @property
    def prepared_bytes(self):
        return super().prepared_bytes+sum(p.logical_bytes for p in self._projections)
    def prepare_projection(self,code,activation,*,active=(0,1,2),project_roles=False,zones=None):
        weights=self._check(code,activation);active=tuple(active)
        if not active or len(set(active))!=len(active)or any(type(i)is not int or i not in (0,1,2)for i in active)or type(project_roles)is not bool:raise ValueError('typed projection mask')
        pairs=tuple(k for k,(i,j)in enumerate(PAIRS)if i in active and j in active);ids=(active if project_roles else())+tuple(k+3 for k in pairs)
        if not ids:raise ValueError('no projected source block')
        sel=tuple(activation.zones)if zones is None else tuple(zones)
        if len(set(sel))!=len(sel)or any(type(z)is not int or z not in weights for z in sel):raise ValueError('projection source scope must be current ZAP subset')
        sel=tuple(sorted(sel))
        for p in self._projections:
            if p.active==active and p.project_roles==project_roles and p.zones==sel:return p
        pages=[];offsets=[]
        for z in sel:
            ps=self._buckets.get(z,())
            if not ps:continue
            a=len(pages);pages.extend(ps);offsets.append((z,a,len(pages)))
        pages=tuple(pages);slices=self.bank.layout.slices
        if not pages:
            p=ProjectionView(active,ids,project_roles,sel,self.revision,self._issuer,code.fingerprint,pages,tuple(offsets),(),(),0,0)
            self._guard();self._projections.add(p);return p
        widths=tuple(slices[i].stop-slices[i].start for i in ids);remaining=self.max_prepared_bytes-self.prepared_bytes
        if remaining<1:raise MemoryError('no retained projection budget')
        ranks,needed=allocate_ranks(widths,len(pages),remaining)
        blocks=[];build_source=0
        for i,k,d in zip(ids,ranks,widths):
            sl=slices[i];mat=np.empty((len(pages),d),np.float32)
            for j,page in enumerate(pages):
                v=page.payload[sl];mat[j]=v;build_source+=v.nbytes
            blocks.append(pack_projection(i,mat,k))
        actual=sum(b.logical_bytes for b in blocks)
        if actual!=needed:raise RuntimeError('projection retained budget mismatch')
        p=ProjectionView(active,ids,project_roles,sel,self.revision,self._issuer,code.fingerprint,pages,tuple(offsets),tuple(blocks),ranks,actual,build_source)
        self._guard();self._projections.add(p);return p

    def read_projected_C(self,screens,prepared,code,activation,*,chart=None,delta=None,phase_roles=ROLES,zones=None,threshold=.2,limit=2):
        """Native exact ranking with only contractive-basis upper pruning."""
        self._guard();screens=tuple(screens)
        if not isinstance(prepared,ProjectionView)or prepared not in self._projections or prepared.owner is not self._issuer or prepared.revision!=self.revision:raise ValueError('foreign or stale projection screen')
        active=prepared.active;threshold=number(threshold,-1,1)
        if limit is not None:integer(limit,1)
        if prepared.project_roles:
            if screens:raise ValueError('projected roles cannot be replaced with other role views')
        else:
            for p in screens:self._screen_guard(p)
            if tuple(p.role for p in screens)!=active:raise ValueError('canonical role mask mismatch')
        ctx=self._read_context(code,activation,chart,delta,phase_roles,zones);sel=ctx.selection;weights=ctx.weights
        if not set(sel)<=set(prepared.zones):raise ValueError('projection missing current selected scope')
        if any((p.slab is None and prepared.pages)or p.offsets!=prepared.offsets or p.zones!=prepared.zones for p in screens):raise ValueError('canonical slab scopes must exactly match projection source')
        if prepared.pages and any(p.slab.pages!=prepared.pages for p in screens):raise RuntimeError('projection source census mismatch')
        pairs=tuple(k for k,(i,j)in enumerate(PAIRS)if i in active and j in active);total=len(active)+len(pairs);slices=self.bank.layout.slices
        query={i:ctx.oriented.fields[i]for i in active};qn={i:np.linalg.norm(query[i])for i in active};calls=0
        if any(z in sel for z,_,_ in prepared.offsets):
            for k in pairs:
                i,j=PAIRS[k];query[k+3]=self.bank.operator.pair(query[i],query[j],k);qn[k+3]=np.linalg.norm(query[k+3]);calls+=1
        pages=[];ranks=[];ws=[];pair_arrays=[];contexts={};rows=pth=local=basis_bytes=query_bytes=context_builds=transforms=matcalls=promotion=promotion_peak=0;radius_max=0.
        for run in authorized_runs(prepared.offsets,sel):
            a,e=run[0][1],run[-1][2];ps=prepared.pages[a:e];w=run_weights(run,weights);rows+=len(ps);upper=np.zeros(len(ps),np.float64)
            for i,p in zip(active,screens):
                b=slice_role(p.slab,a,e);_,_,u,_=role_bounds(b,query[i]);upper+=u;local+=b.logical_bytes;matcalls+=1
                if b.storage in ('int8','int16'):
                    pb=b.matrix.size*4;promotion+=pb;promotion_peak=max(promotion_peak,pb)
            pair_uppers=[]
            for block in prepared.blocks:
                b=sliced_projection(block,a,e);u,rad,lb,mm,pc,built,gathered=_projected_upper(b,query[b.index],contexts.get(b.index));contexts[b.index]=pc
                upper+=u;radius_max=max(radius_max,rad);local+=lb;matcalls+=mm;context_builds+=built;transforms+=gathered
                basis_bytes+=gathered*b.basis_bytes;query_bytes+=gathered*b.rank*4
                if b.index>=3:pair_uppers.append(u)
            upper=np.minimum(1.,upper/total+8e-15);keep=np.flatnonzero(upper>=threshold);pth+=len(ps)-len(keep)
            pages.extend(ps[int(i)]for i in keep);ranks.append(np.nextafter(upper[keep]*w[keep],np.inf));ws.append(w[keep])
            if pairs:pair_arrays.append(np.stack(pair_uppers,axis=1)[keep])
        rank=np.concatenate(ranks)if ranks else np.empty(0,np.float64);wvals=np.concatenate(ws)if ws else np.empty(0,np.float64);pair_upper_rows=np.concatenate(pair_arrays)if pair_arrays else np.empty((len(rank),len(pairs)))
        order=np.argsort(-rank,kind='stable')if limit is not None else np.arange(len(rank));admitted=[];rank_pruned=role_rows=rread=iread=payload=refined=fully=0;truncated=False
        def prunable(u,w):
            nonlocal pth,rank_pruned,truncated
            if u<threshold:pth+=1;return True
            if limit is not None and len(admitted)>=limit and u*w<admitted[-1][0]*admitted[-1][1]:
                rank_pruned+=1;truncated=True;return True
            return False
        for pos,ix in enumerate(order):
            if limit is not None and len(admitted)>=limit and rank[ix]<admitted[-1][0]*admitted[-1][1]:
                rank_pruned+=len(order)-pos;truncated=True;break
            p=pages[ix];w=float(wvals[ix]);fs=[0.]*3;ps=[0.]*3;role_rows+=1
            for i in active:
                v=p.payload[slices[i]];fs[i]=_cos(query[i],v,qn[i]);rread+=1;payload+=v.nbytes
            known=sum(fs[i]for i in active);remaining={k:float(u)for k,u in zip(pairs,pair_upper_rows[ix])}
            if prunable((known+sum(remaining.values()))/total+8e-15,w):continue
            if pairs:refined+=1
            for j,k in enumerate(pairs):
                v=p.payload[slices[k+3]];ps[k]=_cos(query[k+3],v,qn[k+3]);iread+=1;payload+=v.nbytes;remaining[k]=ps[k]
                if j+1<len(pairs)and prunable((known+sum(remaining.values()))/total+8e-15,w):break
            else:
                fully+=1;score=sum([fs[i]for i in active]+[ps[k]for k in pairs])/total
                if score<threshold:continue
                admitted.append((score,w,p,tuple(fs),tuple(ps)))
                if limit is not None:
                    admitted.sort(key=_ordered)
                    if len(admitted)>limit:admitted.pop();truncated=True
        if limit is None:admitted.sort(key=_ordered)
        hits=tuple(LocalResonance(p,p.fingerprint,fs,ps,score,w)for score,w,p,fs,ps in admitted)
        self._guard();first=self._reads==0
        counts=ReadCounts(rows,len(self._pages)if first else 0,rows,rread,iread,payload,calls,refined,pth,rank_pruned,int(first),sum(h.page.payload.nbytes for h in hits))
        self._reads+=1;covered=set(sel)==set(ctx.activation_zones);certificate=covered or self._unseen_certificate(sel,ctx.activation_zones,ctx.activation_weights,hits,limit)
        r=ReadResult(ctx.origin_sha,ctx.oriented_sha,ctx.orientation_sha,self.revision,ctx.activation_zones,ctx.activation_weights,sel,active,threshold,limit,hits,counts,covered and not truncated,not truncated,certificate,self._issuer,ctx.activation_pin)
        self._issued.add(r)
        return ProjectionRead(r,ProjectionStats(sum(p.logical_bytes for p in screens)+prepared.logical_bytes,sum(p.build_source_bytes for p in screens)+prepared.build_source_bytes,
                    local,basis_bytes,query_bytes,context_builds,transforms,matcalls,rows,role_rows,fully,radius_max,pair_upper_rows.nbytes,promotion,promotion_peak))

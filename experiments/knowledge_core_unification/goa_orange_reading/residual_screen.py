"""R12: certified compact native interaction upper bounds, exact final ranking."""
from __future__ import annotations
from dataclasses import dataclass
import weakref
import numpy as np
from .role_screen import role_bounds,slice_role,_gamma,_frozen_typed
from .multi_screen import _upper_norm64
from .hybrid_screen import HybridScreenSession
from .reading import LocalResonance,ReadCounts,ReadResult,_cos,_ordered
from .slab import authorized_runs,run_weights
from ziwago.memory.native_knowledge_core import ROLES,PAIRS,integer,number,frozen

@dataclass(frozen=True,eq=False)
class ResidualBlock:
    pair:int
    coords:np.ndarray
    remaining:np.ndarray
    width:int
    matrix:np.ndarray
    norm32:np.ndarray
    norm64:np.ndarray
    residual64:np.ndarray
    @property
    def array_bytes(self):return sum(x.nbytes for x in (self.matrix,self.norm32,self.norm64,self.residual64))
    @property
    def index_bytes(self):return self.coords.nbytes+self.remaining.nbytes
    @property
    def logical_bytes(self):return self.array_bytes+self.index_bytes

@dataclass(frozen=True,eq=False)
class ResidualView:
    active:tuple
    zones:tuple
    revision:int
    owner:object
    preparation_source_sha:str
    coordinates:int
    selection_policy:str
    pages:tuple
    offsets:tuple
    blocks:tuple
    logical_bytes:int
    build_source_bytes:int

@dataclass(frozen=True)
class ResidualStats:
    prepared_bytes:int
    build_source_bytes:int
    local_matrix_bytes_read:int
    promotion_bytes_total:int
    promotion_peak_bytes:int
    pages_screened:int
    pages_exact_roles:int
    pages_fully_scored:int
    matrix_calls:int
    max_residual_radius:float
    candidate_upper_bytes:int
    query_gather_bytes:int
    query_index_bytes:int
    query_context_builds:int
    query_projection_builds:int
    query_context_reuses:int
    canonical_threshold_rejected:int
    interaction_rows_screened:int
    prepared_pair_gather_bytes:int

@dataclass(frozen=True,eq=False)
class ResidualRead:
    receipt:ReadResult
    stats:ResidualStats

def pack_residual(pair,source,coords):
    source=np.asarray(source)
    if source.dtype!=np.float32 or source.ndim!=2 or not np.isfinite(source).all():raise ValueError('finite native FP32 interaction required')
    d=source.shape[1];coords=tuple(coords)
    if not 1<=len(coords)<=d or tuple(sorted(set(coords)))!=coords or min(coords)<0 or max(coords)>=d:raise ValueError('invalid coordinate subset')
    remaining=tuple(i for i in range(d) if i not in set(coords));norm64=_upper_norm64(source);norm32=np.array([np.linalg.norm(row) for row in source],np.float32)
    if not np.isfinite(norm32).all():raise ValueError('unsupported native norm')
    residual=_upper_norm64(source[:,remaining]) if remaining else np.zeros(len(source))
    return ResidualBlock(pair,_frozen_typed(coords,np.uint16),_frozen_typed(remaining,np.uint16),d,frozen(source[:,coords]),frozen(norm32),_frozen_typed(norm64,np.float64),_frozen_typed(residual,np.float64))

def sliced_residual(block,a,b):
    return ResidualBlock(block.pair,block.coords,block.remaining,block.width,block.matrix[a:b],block.norm32[a:b],block.norm64[a:b],block.residual64[a:b])

def selected_residual(block,keep):
    """View contiguous eligible rows, otherwise copy only eligible rows.
    Return actual source-to-scratch numerical bytes (zero for a view).
    Coordinate arrays remain the original immutable shared indices.
    """
    if len(keep)==0:raise ValueError('empty pair subset is not a matrix read')
    if int(keep[-1])-int(keep[0])+1==len(keep):
        return sliced_residual(block,int(keep[0]),int(keep[-1])+1),0
    b=ResidualBlock(block.pair,block.coords,block.remaining,block.width,block.matrix[keep],block.norm32[keep],block.norm64[keep],block.residual64[keep])
    return b,b.array_bytes

@dataclass(frozen=True,eq=False)
class _ResidualQuery:
    # Private, short-lived context created only from the actual query and
    # immutable prepared coordinate arrays. Never issued to consumers.
    query:np.ndarray
    coords:np.ndarray
    remaining:np.ndarray
    pair:int
    norm64:float
    norm32:object
    selected:np.ndarray|None=None
    residual64:float=0.

def _pair_upper(block,q,context=None):
    """Cauchy–Schwarz on omitted coordinates + conservative native FP32 error.

    Selected FP32 components are unquantized; their FP32 dot is bounded.
    Full exact-native FP32 norm product is reproduced including zero cutoff.
    Native FP32 dot summation bound covers cancellation, underflow and any
    supported CPU reduction order across original full pair width.
    """
    q=np.asarray(q);d=q.size
    if q.dtype!=np.float32 or q.ndim!=1 or d!=block.width or not 1<=d<=512:raise ValueError('invalid native query interaction')
    built=int(context is None)
    if context is None:
        context=_ResidualQuery(q,block.coords,block.remaining,block.pair,float(_upper_norm64(q)),np.linalg.norm(q))
    elif context.query is not q or context.coords is not block.coords or context.remaining is not block.remaining or context.pair!=block.pair:
        raise ValueError('query residual context scope mismatch')
    q64=context.norm64;qn=context.norm32;den32=block.norm32*qn
    if not np.isfinite(den32).all():raise ValueError('unsafe norm product')
    valid=den32>1e-12;rows=len(valid)
    if not valid.any():return np.zeros(rows),0.,block.norm32.nbytes,0,context,built,0
    coords=block.coords;remaining=block.remaining
    gathered=int(context.selected is None)
    if gathered:
        context=_ResidualQuery(q,coords,remaining,block.pair,q64,qn,q[coords],float(_upper_norm64(q[remaining])) if remaining.size else 0.)
    qres=context.residual64
    # Selected source and query remain actual native FP32 components.
    # BLAS reduction order can differ; its own gamma bound covers it.
    qsub=context.selected;raw=block.matrix@qsub
    if raw.dtype!=np.float32:raise ValueError('unsupported screen accumulation dtype')
    dot=raw.astype(np.float64)
    pnorm=block.norm64;prod=pnorm*q64
    if not np.isfinite(dot).all() or np.any(prod>1e30):raise ValueError('unsafe residual interval')
    u32=float(np.finfo(np.float32).eps)/2;u64=float(np.finfo(np.float64).eps)/2
    radius=np.nextafter(block.residual64*qres,np.inf)
    err=_gamma(2*d+4,u32)*prod+_gamma(2*len(coords)+4,u32)*prod+radius+16*u64*prod+4*(2*d+4)*float(np.finfo(np.float32).tiny)
    den=np.where(valid,den32.astype(np.float64),1.);center=dot/den
    upper=np.where(valid,center+err/den+u32*(np.abs(center)+err/den)+32*u64,0.)
    if not np.isfinite(upper).all():raise ValueError('unsafe residual upper bound')
    return np.clip(upper,-1.,1.),float(np.max(np.where(valid,radius/den,0.),initial=0.)),block.array_bytes+gathered*block.index_bytes,1,context,built,gathered

def pair_upper(block,q):
    """Standalone checked interval; no reuse across calls."""
    return _pair_upper(block,q)[:4]

class ResidualScreenSession(HybridScreenSession):
    """Prepared canonical roles plus compact source-current interaction bound."""
    def __init__(self,bank,*,max_prepared_bytes):
        super().__init__(bank,max_prepared_bytes=max_prepared_bytes);self._residual=weakref.WeakSet()
    @property
    def prepared_bytes(self):
        return super().prepared_bytes+sum(p.logical_bytes for p in self._residual)
    def prepare_residual(self,code,activation,*,active=(0,1,2),coordinates=16,zones=None,selection_policy='stride'):
        if selection_policy not in ("stride","energy"):raise ValueError("unsupported residual coordinate policy")
        weights=self._check(code,activation);active=tuple(active)
        if not active or len(set(active))!=len(active) or any(type(i) is not int or i not in (0,1,2) for i in active):raise ValueError('typed active mask')
        integer(coordinates,1);pairs=tuple(k for k,(i,j) in enumerate(PAIRS) if i in active and j in active)
        if not pairs:raise ValueError('residual screen needs native pair')
        sel=tuple(activation.zones) if zones is None else tuple(zones)
        if len(set(sel))!=len(sel) or any(type(z) is not int or z not in weights for z in sel):raise ValueError('prepared zones must be an authoritative ZAP subset')
        sel=tuple(sorted(sel))
        for p in self._residual:
            if p.active==active and p.zones==sel and p.coordinates==coordinates and p.selection_policy==selection_policy:return p
        pages=[];offsets=[]
        for z in sel:
            ps=self._buckets.get(z,())
            if not ps:continue
            a=len(pages);pages.extend(ps);offsets.append((z,a,len(pages)))
        pages=tuple(pages);slices=self.bank.layout.slices
        needed=sum(len(pages)*(min(coordinates,slices[k+3].stop-slices[k+3].start)*4+20)+2*(slices[k+3].stop-slices[k+3].start) for k in pairs)
        if self.prepared_bytes+needed>self.max_prepared_bytes:raise MemoryError('prepared residual exceeds live array byte budget')
        blocks=[];build_source=0
        for k in pairs:
            sl=slices[k+3];d=sl.stop-sl.start;m=min(coordinates,d);coords=tuple((j*d)//m for j in range(m))
            mat=np.empty((len(pages),d),np.float32)
            for i,p in enumerate(pages):
                v=p.payload[sl];mat[i]=v;build_source+=v.nbytes
            if selection_policy=="energy" and len(pages):
                m64=mat.astype(np.float64);energy=np.einsum("ij,ij->j",m64,m64)
                if not np.isfinite(energy).all():raise ValueError("unsupported source coordinate energy")
                coords=tuple(sorted(map(int,np.argsort(-energy,kind="stable")[:m])))
            blocks.append(pack_residual(k,mat,coords))
        p=ResidualView(active,sel,self.revision,self._issuer,code.fingerprint,coordinates,selection_policy,pages,tuple(offsets),tuple(blocks),sum(b.logical_bytes for b in blocks),build_source)
        if p.logical_bytes!=needed:raise RuntimeError('residual accounting mismatch')
        self._guard();self._residual.add(p);return p
    def read_residual_C(self,screens,residual,code,activation,*,chart=None,delta=None,
                      phase_roles=ROLES,zones=None,threshold=.2,limit=2,adaptive_order=False,reuse_query_context=False,lazy_pair_threshold=False):
        screens=tuple(screens)
        if not 1<=len(screens)<=3:raise ValueError('one to three distinct prepared canonical roles')
        for p in screens:self._screen_guard(p)
        if not isinstance(residual,ResidualView) or residual not in self._residual or residual.owner is not self._issuer or residual.revision!=self.revision:raise ValueError("foreign or stale residual screen")
        if any(type(x) is not bool for x in (adaptive_order,reuse_query_context,lazy_pair_threshold)):raise ValueError('typed adaptive/reuse/lazy flags')
        active=tuple(p.role for p in screens)
        if active!=residual.active:raise ValueError('residual role mask mismatch')
        if len(set(active))!=len(active):raise ValueError('duplicate prepared role')
        threshold=number(threshold,-1,1)
        if limit is not None:integer(limit,1)
        ctx=self._read_context(code,activation,chart,delta,phase_roles,zones);sel=ctx.selection;weights=ctx.weights
        if any(not set(sel)<=set(p.zones) for p in screens):raise ValueError('prepared canonical roles do not cover selected zones')
        pairs=tuple(k for k,(i,j) in enumerate(PAIRS) if i in active and j in active);total=len(active)+len(pairs);slices=self.bank.layout.slices
        q={i:ctx.oriented.fields[i] for i in active};qn={i:np.linalg.norm(q[i]) for i in active}
        pages=[];ranks=[];ws=[];rows=pth=local=promotion=promotion_peak=0
        if not set(sel)<=set(residual.zones):raise ValueError('residual screen missing current selected zones')
        # Match prepared source row addresses, not just zone counts. Require
        # corresponding slab scopes; this is intentionally a narrow optional
        # prepared path, never a hidden gather over dormant role matrices.
        if any((p.slab is None and residual.pages) or p.offsets!=residual.offsets or p.zones!=residual.zones for p in screens):raise ValueError('canonical slab scopes must exactly match residual screen')
        if residual.pages and any(p.slab.pages!=residual.pages for p in screens):raise RuntimeError('residual source census mismatch')
        matrix_calls=0;radius_max=0.;qpair={};pair_norm={};pair_arrays=[];query_gather=query_indices=context_builds=projection_builds=context_reuses=canonical_rejected=pair_rows=pair_gather=0;contexts={}
        if not lazy_pair_threshold and any(z in sel for z,_,_ in residual.offsets):
            for k in pairs:
                i,j=PAIRS[k];qpair[k]=self.bank.operator.pair(q[i],q[j],k);pair_norm[k]=np.linalg.norm(qpair[k])
        for run in authorized_runs(residual.offsets,sel):
            a,e=run[0][1],run[-1][2];ps=residual.pages[a:e];w=run_weights(run,weights)
            rows+=len(ps);upper=np.zeros(len(ps),dtype=np.float64)
            for i,p in zip(active,screens):
                b=slice_role(p.slab,a,e);matrix_calls+=1
                _,_,u,err=role_bounds(b,q[i]);upper+=u;local+=b.logical_bytes
                if b.storage in ('int16','int8'):
                    pb=b.matrix.size*4;promotion+=pb;promotion_peak=max(promotion_peak,pb)
            # This is solely a certified threshold filter. No guessed
            # incumbent/top-k cutoff; every omitted pair cosine is <=1.
            eligible=None
            if lazy_pair_threshold:
                keep=np.flatnonzero(np.minimum(1.,(upper+len(pairs))/total+8e-15)>=threshold)
                rejected=len(ps)-len(keep);canonical_rejected+=rejected;pth+=rejected
                if not len(keep):continue
                if rejected:
                    eligible=keep;ps=tuple(ps[int(i)] for i in keep);w=w[keep];upper=upper[keep]
            pair_uppers=[]
            for block in residual.blocks:
                b=sliced_residual(block,a,e)
                if eligible is not None:
                    b,copied=selected_residual(b,eligible);pair_gather+=copied;local+=copied
                if b.pair not in qpair:
                    i,j=PAIRS[b.pair];qpair[b.pair]=self.bank.operator.pair(q[i],q[j],b.pair);pair_norm[b.pair]=np.linalg.norm(qpair[b.pair])
                pair_rows+=len(b.matrix)
                u,rad,lb,mm,pc,built,gathered=_pair_upper(b,qpair[b.pair],contexts.get(b.pair) if reuse_query_context else None)
                if reuse_query_context:contexts[b.pair]=pc
                upper+=u;pair_uppers.append(u);radius_max=max(radius_max,rad);local+=lb;matrix_calls+=mm;query_gather+=gathered*b.width*4;query_indices+=gathered*b.index_bytes
                context_builds+=built;projection_builds+=gathered;context_reuses+=1-built
            upper=np.minimum(1.,upper/total+8e-15);keep=np.flatnonzero(upper>=threshold);pth+=len(ps)-len(keep)
            pages.extend(ps[int(i)] for i in keep);ranks.append(np.nextafter(upper[keep]*w[keep],np.inf));ws.append(w[keep]);pair_arrays.append(np.stack(pair_uppers,axis=1)[keep])
        rank=np.concatenate(ranks) if ranks else np.empty(0,dtype=np.float64);wvals=np.concatenate(ws) if ws else np.empty(0,dtype=np.float64);pair_upper_rows=np.concatenate(pair_arrays) if pair_arrays else np.empty((0,len(pairs)))
        order=np.argsort(-rank,kind='stable') if limit is not None else np.arange(len(rank));admitted=[];rank_pruned=role_rows=rread=iread=payload=refined=fully=0;truncated=False
        def prunable(u,w):
            nonlocal pth,rank_pruned,truncated
            if u<threshold:pth+=1;return True
            if limit is not None and len(admitted)>=limit and u*w < admitted[-1][0]*admitted[-1][1]:
                rank_pruned+=1;truncated=True;return True
            return False
        def pair_score(page,k):
            nonlocal iread,payload
            if k not in qpair:
                i,j=PAIRS[k];qpair[k]=self.bank.operator.pair(q[i],q[j],k);pair_norm[k]=np.linalg.norm(qpair[k])
            v=page.payload[slices[k+3]];iread+=1;payload+=v.nbytes
            return _cos(qpair[k],v,pair_norm[k])
        for pos,ix in enumerate(order):
            if limit is not None and len(admitted)>=limit and rank[ix]<admitted[-1][0]*admitted[-1][1]:
                rank_pruned+=len(order)-pos;truncated=True;break
            p=pages[ix];w=float(wvals[ix]);fs=[0.]*3;ps=[0.]*3;role_rows+=1
            for i in active:
                v=p.payload[slices[i]];fs[i]=_cos(q[i],v,qn[i]);rread+=1;payload+=v.nbytes
            known=sum(fs[i] for i in active);remaining={k:float(u) for k,u in zip(pairs,pair_upper_rows[ix])}
            if prunable((known+sum(remaining.values()))/total+8e-15,w):continue
            if pairs:refined+=1
            porder=(sorted(pairs,key=lambda k:(-(1.-fs[PAIRS[k][0]]*fs[PAIRS[k][1]])/(slices[k+3].stop-slices[k+3].start),k)) if adaptive_order else pairs)
            for j,k in enumerate(porder):
                ps[k]=pair_score(p,k);remaining[k]=ps[k]
                if j+1<len(pairs) and prunable((known+sum(remaining.values()))/total+8e-15,w):break
            else:
                fully+=1;score=sum([fs[i] for i in active]+[ps[k] for k in pairs])/total
                if score<threshold:continue
                admitted.append((score,w,p,tuple(fs),tuple(ps)))
                if limit is not None:
                    admitted.sort(key=_ordered)
                    if len(admitted)>limit:admitted.pop();truncated=True
        if limit is None:admitted.sort(key=_ordered)
        hits=tuple(LocalResonance(p,p.fingerprint,fs,ps,score,w) for score,w,p,fs,ps in admitted)
        self._guard();first=self._reads==0
        counts=ReadCounts(rows,len(self._pages) if first else 0,rows,rread,iread,payload,len(qpair),refined,pth,rank_pruned,int(first),sum(h.page.payload.nbytes for h in hits))
        self._reads+=1;covered=set(sel)==set(ctx.activation_zones);certificate=covered or self._unseen_certificate(sel,ctx.activation_zones,ctx.activation_weights,hits,limit)
        r=ReadResult(ctx.origin_sha,ctx.oriented_sha,ctx.orientation_sha,self.revision,ctx.activation_zones,ctx.activation_weights,sel,active,threshold,limit,hits,counts,covered and not truncated,not truncated,certificate,self._issuer,ctx.activation_pin)
        self._issued.add(r)
        return ResidualRead(r,ResidualStats(sum(p.logical_bytes for p in screens)+residual.logical_bytes,sum(p.build_source_bytes for p in screens)+residual.build_source_bytes,local,promotion,promotion_peak,rows,role_rows,fully,matrix_calls,radius_max,pair_upper_rows.nbytes,query_gather,query_indices,context_builds,projection_builds,context_reuses,canonical_rejected,pair_rows,pair_gather))

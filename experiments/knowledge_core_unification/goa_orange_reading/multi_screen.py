"""R08: opt-in interval-screened multi-role C including native pair sketches.

All authoritative query blocks use the stock CountSketch operator. Prepared
matrices are temporary and restricted to a currently authorized ZAP zone set.
Only conservative block-cosine upper bounds may prune; actual original FP32
cosines in native role/pair sum order always decide emitted top-k/thresholds.
"""
from __future__ import annotations
from dataclasses import dataclass
import weakref
from .slab import authorized_runs,run_weights,offsets_for
import numpy as np
from .reading import (LocalReadingSession, LocalPhaseChart, LocalResonance,ReadCounts,ReadResult,
                      _activation_pin,_cos,_ordered,_f64)
from .role_screen import STORAGES,_frozen_typed,_gamma
from ziwago.memory.native_knowledge_core import ROLES,PAIRS,frozen,integer,number


@dataclass(frozen=True,eq=False)
class BlockMatrix:
    index: int
    storage: str
    matrix: np.ndarray
    native_norms: np.ndarray
    norm64_upper: np.ndarray
    scales: np.ndarray|None
    errors: np.ndarray|None

    @property
    def logical_bytes(self):
        return self.matrix.nbytes+self.native_norms.nbytes+self.norm64_upper.nbytes+(0 if self.scales is None else self.scales.nbytes+self.errors.nbytes)


@dataclass(frozen=True,eq=False)
class ZoneMatrices:
    zone: int
    pages: tuple
    blocks: tuple[BlockMatrix,...]


@dataclass(frozen=True,eq=False)
class PreparedCView:
    active: tuple[int,...]
    block_ids: tuple[int,...]
    storage: str
    zones: tuple[int,...]
    preparation_source_sha: str
    revision: int
    groups: tuple[ZoneMatrices,...]
    logical_bytes: int
    build_source_bytes: int
    issuer: object
    slab: ZoneMatrices|None = None
    offsets: tuple = ()
    packing: str = "zones"


@dataclass(frozen=True)
class MultiScreenStats:
    prepared_bytes: int
    build_source_bytes: int
    local_matrix_bytes_read: int
    promotion_bytes_total: int
    promotion_peak_bytes: int
    pages_screened: int
    pages_exact: int
    exact_blocks_read: int
    zero_cosine_rows: int
    max_block_cos_error_bound: float
    matrix_calls: int = 0


@dataclass(frozen=True,eq=False)
class MultiScreenRead:
    receipt: ReadResult
    stats: MultiScreenStats


def _blocks(active):
    pairs=tuple(k for k,(i,j) in enumerate(PAIRS) if i in active and j in active)
    return active+tuple(k+3 for k in pairs)


def _upper_norm64(x):
    """Finite double norm + positive rounding allowance for <=512 terms."""
    a=np.asarray(x,dtype=np.float64)
    d=a.shape[-1];u64=float(np.finfo(np.float64).eps)/2.
    n=np.linalg.norm(a,axis=-1)
    out=np.nextafter(n*(1.+_gamma(2*d+4,u64)),np.inf)
    if np.any(~np.isfinite(out)) or np.any(out>1e6):raise ValueError('unsupported block norm/overflow')
    return out


def _pack(index,src,norms,storage):
    """Per-row symmetric grid for unequal-scale interaction blocks.

    Source roles and interactions need not share norms. Cache exact FP32
    native norms, plus an upward FP64 upper norm and (integer format only)
    fixed per-row dequantization scale and verified absolute L2 error bound.
    """
    up=_upper_norm64(src)
    if not np.isfinite(norms).all() or np.any(norms<0):raise ValueError('unsupported native block norm')
    if storage=='fp64':return BlockMatrix(index,storage,_f64(src),frozen(norms),_f64(up),None,None)
    if storage=='fp32':return BlockMatrix(index,storage,frozen(src),frozen(norms),_f64(up),None,None)
    dtype=STORAGES[storage];top=np.iinfo(dtype).max
    a=src.astype(np.float64);mx=np.max(np.abs(a),axis=1);scale=np.where(mx>0,mx/float(top),1.)
    if not np.isfinite(scale).all() or np.any(scale<=0):raise ValueError('unsupported integer block scale')
    k=np.clip(np.rint(a/scale[:,None]),-top,top).astype(dtype)
    # True row lies within its own grid endpoints. Guard division, rounding,
    # endpoint multiplication and residual norm rounding in double precision.
    margin=64.*np.finfo(np.float64).eps*np.maximum(mx,np.finfo(np.float64).tiny)
    error=np.where(mx>0,np.sqrt(float(a.shape[1]))*(.5*scale+margin)+margin,0.)
    actual=np.linalg.norm(a-k.astype(np.float64)*scale[:,None],axis=1)
    if not np.isfinite(error).all() or not np.isfinite(actual).all() or np.any(actual>error):raise ValueError('integer block packing outside certified error')
    return BlockMatrix(index,storage,_frozen_typed(k,dtype),frozen(norms),_f64(up),_f64(scale),_f64(error))


def block_bounds(block:BlockMatrix,q):
    """Intervals around native clipped cosine, including zero/near-zero blocks.

    CPU IEEE FP32/64 only. Native FP32 norm product is reproduced exactly;
    native zero cutoff n<=1e-12 is handled without any approximation. For a
    valid pair use gamma_(2d+4) accumulation bounds for the original dot and
    packed dot, plus ||q||*||p-p_hat|| for verified quantization. Int8/16
    promotion occurs before FP32 dot; restore per-row float64 scale. Every
    surviving page is re-scored with the unmodified stock cosine.
    """
    q=np.asarray(q);d=q.size
    if q.dtype!=np.float32 or q.ndim!=1 or q.shape[0]!=block.matrix.shape[1] or not 1<=d<=512:
        raise ValueError('unsupported query block')
    if block.storage not in STORAGES or block.matrix.dtype!=STORAGES[block.storage]:raise ValueError('unsupported block storage')
    nq=float(_upper_norm64(q));qnorm=np.linalg.norm(q)
    if not np.isfinite(qnorm) or qnorm<0:raise ValueError('unsupported native query norm')
    denom32=block.native_norms*qnorm
    if denom32.dtype!=np.float32 or not np.isfinite(denom32).all():raise ValueError('unsupported native norm product')
    den64=denom32.astype(np.float64);valid=den64>1e-12;zero=int((~valid).sum());rows=len(valid)
    if not valid.any():
        z=np.zeros(rows,dtype=np.float64)
        return z,z.copy(),z.copy(),z.copy(),zero,block.native_norms.nbytes,0
    pn=block.norm64_upper
    if not np.isfinite(pn).all() or np.any(pn<0) or np.any(pn*nq>1e30):raise ValueError('unsafe norm product')
    promoted=0
    if block.storage=='fp64':
        raw=block.matrix@q.astype(np.float64);scale=np.ones(rows,dtype=np.float64);quant=np.zeros(rows,dtype=np.float64);approx_u=float(np.finfo(np.float64).eps)/2.
    elif block.storage=='fp32':
        dot=block.matrix@q
        if dot.dtype!=np.float32:raise ValueError('unsupported approximate accumulation dtype')
        raw=dot.astype(np.float64);scale=np.ones(rows,dtype=np.float64);quant=np.zeros(rows,dtype=np.float64);approx_u=float(np.finfo(np.float32).eps)/2.
    else:
        scale=block.scales;quant=block.errors
        if scale is None or quant is None or not np.isfinite(scale).all() or np.any(scale<=0) or not np.isfinite(quant).all() or np.any(quant<0):raise ValueError('invalid integer block interval')
        if nq*np.iinfo(STORAGES[block.storage]).max*np.sqrt(float(d))>1e30:raise ValueError('unsafe integer promoted dot')
        promoted=block.matrix.size*4;dot=block.matrix.astype(np.float32)@q
        if dot.dtype!=np.float32:raise ValueError('unsupported approximate accumulation dtype')
        raw=dot.astype(np.float64)*scale;approx_u=float(np.finfo(np.float32).eps)/2.
    if not np.isfinite(raw).all():raise ValueError('unsafe approximate dot')
    u32=float(np.finfo(np.float32).eps)/2.;u64=float(np.finfo(np.float64).eps)/2.;steps=2*d+4
    native_prod=pn*nq;hat_prod=(pn+quant)*nq
    dot_error=_gamma(steps,u32)*native_prod+_gamma(steps,approx_u)*hat_prod+quant*nq+8*u64*hat_prod
    dot_error+=4.*steps*float(np.finfo(np.float32).tiny)*(1.+np.abs(scale))
    den=np.where(valid,den64,1.)
    approximate=np.where(valid,raw/den,0.)
    err=np.where(valid,dot_error/den+u32*(np.abs(approximate)+dot_error/den)+32*np.finfo(np.float64).eps,0.)
    if not np.isfinite(approximate).all() or not np.isfinite(err).all():raise ValueError('nonfinite block interval')
    return np.clip(approximate,-1.,1.),np.clip(approximate-err,-1.,1.),np.clip(approximate+err,-1.,1.),err,zero,block.logical_bytes,promoted


def slice_group(g,a,e,zone=-1,pages=None):
    def sl(x):return None if x is None else x[a:e]
    return ZoneMatrices(zone,g.pages[a:e] if pages is None else pages,tuple(BlockMatrix(b.index,b.storage,sl(b.matrix),sl(b.native_norms),sl(b.norm64_upper),sl(b.scales),sl(b.errors)) for b in g.blocks))

def group_runs(prepared,selection,weights):
    if prepared.slab is None:
        for g in prepared.groups:
            if g.zone in selection:yield g,np.full(len(g.pages),weights[g.zone])
    else:
        for run in authorized_runs(prepared.offsets,selection):
            yield slice_group(prepared.slab,run[0][1],run[-1][2]),run_weights(run,weights)

class MultiScreenSession(LocalReadingSession):
    """Explicit retained-byte cap for prepared C role/pair matrices.

    Unlike a global geometry store, this copies only requested blocks inside
    currently active zones. Consumer still must call normal qualification.
    """
    def __init__(self,bank,*,max_prepared_bytes):
        super().__init__(bank);self.max_prepared_bytes=integer(max_prepared_bytes,1);self._prepared=weakref.WeakSet()

    @property
    def prepared_bytes(self):return sum(x.logical_bytes for x in self._prepared)

    def prepare_C(self,code,activation,*,active=(0,1,2),zones=None,storage='fp32',packing='zones'):
        if packing not in ("zones","slab"):raise ValueError("invalid packing")
        weights=self._check(code,activation);active=tuple(active)
        if not active or len(set(active))!=len(active) or any(type(i) is not int or i not in (0,1,2) for i in active):raise ValueError('typed active mask')
        if storage not in STORAGES:raise ValueError('unsupported prepared storage')
        sel=tuple(activation.zones) if zones is None else tuple(zones)
        if len(set(sel))!=len(sel) or any(type(z) is not int or z not in weights for z in sel):raise ValueError('prepared zones must be an authoritative ZAP subset')
        sel=tuple(sorted(sel));ids=_blocks(active);slices=self.bank.layout.slices
        for x in self._prepared:
            if x.active==active and x.zones==sel and x.storage==storage and x.packing==packing:return x
        meta=28 if storage.startswith('int') else 12
        row_bytes=sum((slices[i].stop-slices[i].start)*STORAGES[storage].itemsize+meta for i in ids)
        count=sum(len(self._buckets.get(z,())) for z in sel);needed=count*row_bytes
        if self.prepared_bytes+needed>self.max_prepared_bytes:raise MemoryError('prepared C exceeds live array byte budget')
        groups=[];source=0
        for z in sel:
            pages=self._buckets.get(z,())
            if not pages:continue
            blocks=[]
            for i in ids:
                sl=slices[i];d=sl.stop-sl.start;mat=np.empty((len(pages),d),dtype=np.float32);norms=np.empty(len(pages),dtype=np.float32)
                for j,p in enumerate(pages):
                    v=p.payload[sl]
                    if v.dtype!=np.float32 or not np.isfinite(v).all():raise ValueError('malformed current source block')
                    mat[j]=v;norms[j]=np.linalg.norm(v);source+=v.nbytes
                blocks.append(_pack(i,mat,norms,storage))
            groups.append(ZoneMatrices(z,pages,tuple(blocks)))
        slab=None;offsets=()
        if packing=='slab' and groups:
            offsets=offsets_for(groups);bs=[]
            for column in zip(*(g.blocks for g in groups)):
                b=column[0]
                def concat(attr):
                    v=getattr(b,attr)
                    return None if v is None else _frozen_typed(np.concatenate([getattr(x,attr) for x in column]),v.dtype)
                bs.append(BlockMatrix(b.index,storage,concat('matrix'),concat('native_norms'),concat('norm64_upper'),concat('scales'),concat('errors')))
            slab=ZoneMatrices(-1,tuple(p for g in groups for p in g.pages),tuple(bs))
            groups=[slice_group(slab,a,e,z,g.pages) for g,(z,a,e) in zip(groups,offsets)]
        actual=sum(b.logical_bytes for g in groups for b in g.blocks)
        if actual!=needed:raise RuntimeError('prepared C byte budget accounting mismatch')
        p=PreparedCView(active,ids,storage,sel,code.fingerprint,self.revision,tuple(groups),actual,source,self._issuer,slab,offsets,packing)
        self._guard();self._prepared.add(p);return p

    def read_screened_C(self,prepared,code,activation,*,chart=None,delta=None,phase_roles=ROLES,zones=None,threshold=.2,limit=2):
        self._guard()
        if not isinstance(prepared,PreparedCView) or prepared not in self._prepared or prepared.issuer is not self._issuer or prepared.revision!=self.revision:
            raise ValueError('foreign or stale prepared C')
        weights=self._check(code,activation);threshold=number(threshold,-1,1)
        if limit is not None:integer(limit,1)
        sel=tuple(activation.zones) if zones is None else tuple(zones)
        if len(set(sel))!=len(sel) or any(type(z) is not int or z not in weights for z in sel):raise ValueError('read zones must be an authoritative ZAP subset')
        sel=tuple(z for z in activation.zones if z in sel)
        if not set(sel)<=set(prepared.zones):raise ValueError('prepared C missing current selected zones')
        phase_roles=tuple(phase_roles)
        if chart is None:
            if delta is not None:raise ValueError('missing phase chart')
            oriented=code;shift=None
        else:
            if not isinstance(chart,LocalPhaseChart) or delta is None:raise ValueError('chart and shift required')
            oriented=chart.orient(code,delta,phase_roles);shift=chart.shift_fingerprint(delta,phase_roles)
        active=prepared.active;ids=prepared.block_ids;slices=self.bank.layout.slices
        # Stock exact CountSketch on each requested pair, independently of
        # the approximate screen. Query generation overhead is charged.
        query={i:oriented.fields[i] for i in active};calls=0
        if any(g.zone in sel for g in prepared.groups):
            for i in ids:
                if i>=3:
                    a,b=PAIRS[i-3];query[i]=self.bank.operator.pair(oriented.fields[a],oriented.fields[b],i-3);calls+=1
        qnorm={i:np.linalg.norm(q) for i,q in query.items()}
        pages=[];ranks=[];ws=[];rows=pth=local=promote=promotion_peak=zero=matrix_calls=0;maxerr=0.
        for g,w in group_runs(prepared,sel,weights):
            rows+=len(g.pages);upper=np.zeros(len(g.pages),dtype=np.float64)
            if tuple(b.index for b in g.blocks)!=ids:raise RuntimeError('prepared C block order changed')
            for block in g.blocks:
                _,_,u,err,z,lb,pb=block_bounds(block,query[block.index]);upper+=u;zero+=z;local+=lb;promote+=pb;promotion_peak=max(promotion_peak,pb);maxerr=max(maxerr,float(err.max(initial=0.)));matrix_calls+=int(z<len(g.pages))
            # Same native role then interaction sum order, conservative
            # positive FP64 tolerance for summing the interval endpoints.
            upper=np.minimum(1.,upper/len(ids)+8e-15);keep=np.flatnonzero(upper>=threshold);pth+=len(g.pages)-len(keep)
            pages.extend(g.pages[int(i)] for i in keep);ranks.append(np.nextafter(upper[keep]*w[keep],np.inf));ws.append(w[keep])
        upper_rank=np.concatenate(ranks) if ranks else np.empty(0,dtype=np.float64);wvals=np.concatenate(ws) if ws else np.empty(0,dtype=np.float64)
        order=np.argsort(-upper_rank,kind='stable') if limit is not None else np.arange(len(upper_rank));admitted=[];rank_pruned=exact=roles_read=pairs_read=payload=0;truncated=False
        for pos,ix in enumerate(order):
            if limit is not None and len(admitted)>=limit and upper_rank[ix]<admitted[-1][0]*admitted[-1][1]:
                rank_pruned+=len(order)-pos;truncated=True;break
            p=pages[ix];w=float(wvals[ix]);fs=[0.]*3;ps=[0.]*3;exact+=1
            for i in ids:
                v=p.payload[slices[i]];value=_cos(query[i],v,qnorm[i]);payload+=v.nbytes
                if i<3:fs[i]=value;roles_read+=1
                else:ps[i-3]=value;pairs_read+=1
            score=sum([fs[i] for i in active]+[ps[i-3] for i in ids if i>=3])/len(ids)
            if score<threshold:continue
            admitted.append((score,w,p,tuple(fs),tuple(ps)))
            if limit is not None:
                admitted.sort(key=_ordered)
                if len(admitted)>limit:admitted.pop();truncated=True
        if limit is None:admitted.sort(key=_ordered)
        hits=tuple(LocalResonance(p,p.fingerprint,fs,ps,score,w) for score,w,p,fs,ps in admitted)
        self._guard();first=self._reads==0
        counts=ReadCounts(rows,len(self._pages) if first else 0,rows,roles_read,pairs_read,payload,calls,exact if calls else 0,pth,rank_pruned,int(first),sum(h.page.payload.nbytes for h in hits))
        self._reads+=1;covered=set(sel)==set(activation.zones);cert=covered or self._unseen_certificate(sel,tuple(activation.zones),tuple(activation.weights),hits,limit)
        r=ReadResult(code.fingerprint,oriented.fingerprint,shift,self.revision,tuple(activation.zones),tuple(activation.weights),sel,active,threshold,limit,hits,counts,covered and not truncated,not truncated,cert,self._issuer,_activation_pin(activation))
        self._issued.add(r)
        return MultiScreenRead(r,MultiScreenStats(prepared.logical_bytes,prepared.build_source_bytes,local,promote,promotion_peak,rows,exact,roles_read+pairs_read,zero,maxerr,matrix_calls))

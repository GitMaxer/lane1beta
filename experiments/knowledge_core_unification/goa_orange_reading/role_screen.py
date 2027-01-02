"""R02: optional bounded prepared role screening; native-exact final ranking.

The packed role matrix is an ephemeral read-side view, not a persistent HKB
index. Float64 BLAS approximations only establish a conservative upper bound;
any candidate that could survive is rescored with the stock FP32 cosine.
"""
from __future__ import annotations
from dataclasses import dataclass
import weakref
from .slab import authorized_runs,run_weights,offsets_for
import numpy as np

from .reading import (LocalReadingSession, LocalPhaseChart, LocalResonance,
                      ReadCounts, ReadResult, _cos, _f64, _ordered, _activation_pin)
from ziwago.memory.native_knowledge_core import ROLES, frozen, integer, number


@dataclass(frozen=True, eq=False)
class RoleBlock:
    zone: int
    pages: tuple
    matrix: np.ndarray
    native_norms: np.ndarray
    storage: str = "fp64"
    scale: float = 1.
    quant_l2_bound: float = 0.

    @property
    def logical_bytes(self):return self.matrix.nbytes+self.native_norms.nbytes


@dataclass(frozen=True, eq=False)
class PreparedRole:
    role: int
    revision: int
    preparation_source_sha: str
    zones: tuple[int,...]
    storage: str
    blocks: tuple[RoleBlock,...]
    logical_bytes: int
    build_source_bytes: int
    issuer: object
    slab: RoleBlock|None = None
    offsets: tuple = ()
    packing: str = "zones"


@dataclass(frozen=True)
class ScreenStats:
    prepared_bytes: int
    build_source_bytes: int  # one-time setup, not per-query traffic
    matrix_bytes_read: int   # temporary local view, not HKB payload traffic
    rows_screened: int
    rows_exact: int
    max_cos_error_bound: float
    storage: str = "fp64"
    promotion_bytes_total: int = 0
    promotion_peak_bytes: int = 0
    matrix_calls: int = 0


@dataclass(frozen=True,eq=False)
class ScreenRead:
    receipt: ReadResult  # issue/qualify through inherited native-owner seam
    stats: ScreenStats


@dataclass(frozen=True,eq=False)
class _RoleReadContext:
    origin_sha: str
    oriented: object
    oriented_sha: str
    orientation_sha: str|None
    activation_pin: str
    activation_zones: tuple[int,...]
    activation_weights: tuple[float,...]
    selection: tuple[int,...]
    weights: dict


@dataclass(frozen=True)
class BatchRoleStats:
    roles: tuple[int,...]
    prepared_bytes: int
    activation_validations: int
    phase_orientations: int
    unique_source_hashes: int
    source_digest_bytes: int
    matrix_bytes_read: int
    promotion_bytes_total: int
    rows_exact: int
    matrix_calls: int = 0


@dataclass(frozen=True,eq=False)
class BatchRoleRead:
    results: tuple[ScreenRead,...]
    stats: BatchRoleStats

    @property
    def receipts(self):return tuple(x.receipt for x in self.results)


def _gamma(n, unit):
    g=n*unit
    if not 0<=g<1:raise ValueError('unsupported accumulation length')
    return g/(1.-g)


STORAGES={"fp64":np.dtype('<f8'),"fp32":np.dtype('<f4'),"int16":np.dtype('<i2'),"int8":np.dtype('i1')}


def _frozen_typed(x,dtype):
    a=np.ascontiguousarray(x,dtype=dtype)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


def _pack_role(mat,storage):
    """Fixed symmetric integer grid; explicit absolute L2 error certificate."""
    if storage not in STORAGES:raise ValueError('unknown prepared role storage')
    if storage=='fp64':return _f64(mat),1.,0.
    if storage=='fp32':return frozen(mat),1.,0.
    # True source roles are checked <=1.001 in float64 norm. Float32 source
    # values are exactly represented in float64. Nearest grid plus generous
    # FP64 rounding allowance bounds every coordinate, including clipping at
    # integer endpoints (the source max lies inside this fixed global grid).
    top=np.iinfo(STORAGES[storage]).max;scale=1.001/float(top);d=mat.shape[1]
    src=mat.astype(np.float64)
    integers=np.clip(np.rint(src/scale),-top,top).astype(STORAGES[storage])
    margin=64.*np.finfo(np.float64).eps*1.001
    bound=float(np.sqrt(float(d))*(.5*scale+margin)+margin)
    err=src-integers.astype(np.float64)*scale
    if not np.isfinite(err).all() or np.any(np.linalg.norm(err,axis=1)>bound):
        raise ValueError('integer role packing outside its certified error bound')
    return _frozen_typed(integers,STORAGES[storage]),scale,bound


def approximate_dot(block: RoleBlock,q):
    """Unqualified approximate dot; integer promotion precedes accumulation."""
    if (block.storage not in STORAGES or block.matrix.dtype!=STORAGES[block.storage]
        or not np.isfinite(block.scale) or block.scale<=0 or not np.isfinite(block.quant_l2_bound) or block.quant_l2_bound<0):
        raise ValueError('unsupported screen storage')
    if block.storage in ('fp32','fp64') and (block.scale!=1. or block.quant_l2_bound!=0.):
        raise ValueError('invalid unquantized screen parameters')
    if block.storage=='fp64':
        return block.matrix@q.astype(np.float64)
    # int8/int16 integers are EXACT in float32. Explicit promotion prevents
    # integer accumulation overflow and fixes the arithmetic contract. FP32
    # storage takes the no-copy path. This scratch is accounted by ScreenStats.
    dot=block.matrix.astype(np.float32,copy=False)@q
    if dot.dtype!=np.float32:raise ValueError('unsupported approximate accumulation dtype')
    return dot.astype(np.float64)*block.scale


def role_bounds(block: RoleBlock,q):
    """Conservative interval around the exact native FP32 cosine.

    Assumptions: CPU IEEE-754 binary32/binary64 arithmetic, native canonical
    roles of length <=64 and norm in [0.999,1.001] (verified at prepare/read).
    Arbitrary FP32 reduction order costs <=2d+4 multiply/add roundings. The
    product of actual native query and page norms uses the SAME FP32 ops as
    recall. For a packed role p_hat, add ||q|| * ||p-p_hat|| to the interval
    radius, plus separate native and approximate accumulation-rounding bounds.
    Fixed-grid quantization bound is verified against each source row at setup.
    Only the upper bound can prune; exact native scores always decide returned
    ranks. No GPU TF32, integer-accumulator or unchecked overflow claim.
    """
    q=np.asarray(q)
    if q.dtype != np.float32 or q.ndim!=1 or q.shape[0]!=block.matrix.shape[1] or q.size>64:
        raise ValueError('screen requires current FP32 canonical role')
    q64=q.astype(np.float64);q64n=float(np.linalg.norm(q64))
    if not .999<=q64n<=1.001:raise ValueError('unsupported canonical role norm')
    qn=np.linalg.norm(q)
    denom32=block.native_norms*qn
    if denom32.dtype!=np.float32 or not np.isfinite(denom32).all() or np.any(denom32<=1e-12):
        raise ValueError('unsupported native norm product')
    den=denom32.astype(np.float64)
    approximate=approximate_dot(block,q)/den
    # Triangle bound: source p norm<=1.001; dequantized p_hat norm<=1.001+E.
    # The explicit integer->float32 promotion is exact, multiplication and
    # accumulation are bounded after restoring the fixed float64 scale.
    d=q.size;u32=float(np.finfo(np.float32).eps)/2.;u64=float(np.finfo(np.float64).eps)/2.;steps=2*d+4
    e=block.quant_l2_bound;norm_source=1.001**2;norm_hat=1.001*(1.001+e)
    approx_unit=u64 if block.storage=='fp64' else u32
    dot_error=_gamma(steps,u32)*norm_source+_gamma(steps,approx_unit)*norm_hat+1.001*e+8*u64*norm_hat
    dot_error+=4.*steps*float(np.finfo(np.float32).tiny)*(1.+abs(block.scale))
    err=dot_error/den+u32*(np.abs(approximate)+dot_error/den)+32.*np.finfo(np.float64).eps
    if not np.isfinite(approximate).all() or not np.isfinite(err).all():
        raise ValueError('nonfinite role screen; do not prune')
    return np.clip(approximate,-1.,1.),np.clip(approximate-err,-1.,1.),np.clip(approximate+err,-1.,1.),err


def slice_role(b,a,e,zone=-1,pages=None):
    return RoleBlock(zone,b.pages[a:e] if pages is None else pages,b.matrix[a:e],b.native_norms[a:e],b.storage,b.scale,b.quant_l2_bound)

def role_runs(screen,selection,weights):
    if screen.slab is None:
        for b in screen.blocks:
            if b.zone in selection:yield b,np.full(len(b.pages),weights[b.zone])
    else:
        for run in authorized_runs(screen.offsets,selection):
            yield slice_role(screen.slab,run[0][1],run[-1][2]),run_weights(run,weights)

class PreparedRoleSession(LocalReadingSession):
    """Opt-in role scan with explicit live array byte budget.

    `max_prepared_bytes` caps total retained matrix+native norm arrays held
    by live prepared screens; the base immutable page references are reused.
    Build scratch and Python metadata are separate/transient. Releasing a
    prepared object permits another role to use the budget. A changed HKB
    revision invalidates the entire session, including all prepared views.
    """
    def __init__(self, bank, *, max_prepared_bytes):
        super().__init__(bank)
        self.max_prepared_bytes=integer(max_prepared_bytes,1)
        self._screens=weakref.WeakSet()

    @property
    def prepared_bytes(self):return sum(x.logical_bytes for x in self._screens)

    def prepare_role(self,role,code,activation,*,zones=None,storage="fp64",packing="zones"):
        """Prepare only a currently authorized ZAP zone set, never dormant C."""
        weights=self._check(code,activation)
        if packing not in ("zones","slab"):raise ValueError("invalid packing")
        if type(role) is not int or role not in (0,1,2):raise ValueError('typed role index')
        if storage not in STORAGES:raise ValueError('unknown prepared role storage')
        selection=tuple(activation.zones) if zones is None else tuple(zones)
        if len(set(selection))!=len(selection) or any(type(z) is not int or z not in weights for z in selection):
            raise ValueError('prepared zones must be an authoritative ZAP subset')
        selection=tuple(sorted(selection))
        for p in self._screens:
            if p.role==role and p.zones==selection and p.storage==storage and p.packing==packing:return p
        d=self.bank.layout.roles[role];needed=sum(len(self._buckets.get(z,())) for z in selection)*(d*STORAGES[storage].itemsize+4)
        if self.prepared_bytes+needed>self.max_prepared_bytes:
            raise MemoryError('prepared role exceeds live array byte budget')
        if d>64:raise ValueError('unsupported role width')
        blocks=[];source_bytes=0;s=self.bank.layout.slices[role]
        for z in selection:
            ps=self._buckets.get(z,())
            if not ps:continue
            mat=np.empty((len(ps),d),dtype=np.float32)
            nrm=np.empty(len(ps),dtype=np.float32)
            for i,p in enumerate(ps):
                f=p.payload[s]
                if f.dtype!=np.float32 or not np.isfinite(f).all():raise ValueError('malformed current canonical payload')
                nrm[i]=np.linalg.norm(f);mat[i]=f;source_bytes+=f.nbytes
            n64=np.linalg.norm(mat.astype(np.float64),axis=1)
            if not np.isfinite(n64).all() or np.any(n64<.999) or np.any(n64>1.001) or not np.isfinite(nrm).all() or np.any(nrm<=1e-12):
                raise ValueError('unsupported canonical norms')
            packed,scale,error=_pack_role(mat,storage)
            blocks.append(RoleBlock(z,ps,packed,frozen(nrm),storage,scale,error))
        slab=None;offsets=()
        if packing=='slab' and blocks:
            offsets=offsets_for(blocks);first=blocks[0]
            slab=RoleBlock(-1,tuple(p for b in blocks for p in b.pages),
                           _frozen_typed(np.concatenate([b.matrix for b in blocks]),first.matrix.dtype),
                           frozen(np.concatenate([b.native_norms for b in blocks])),storage,first.scale,first.quant_l2_bound)
            blocks=[slice_role(slab,a,e,z,b.pages) for b,(z,a,e) in zip(blocks,offsets)]
        prepared=PreparedRole(role,self.revision,code.fingerprint,selection,storage,tuple(blocks),sum(b.logical_bytes for b in blocks),source_bytes,self._issuer,slab,offsets,packing)
        assert prepared.logical_bytes==needed
        self._guard();self._screens.add(prepared)
        return prepared

    def _screen_guard(self,screen):
        self._guard()
        if not isinstance(screen,PreparedRole) or screen not in self._screens or screen.issuer is not self._issuer or screen.revision!=self.revision:
            raise ValueError('foreign or stale prepared role')

    def _read_context(self,code,activation,chart,delta,phase_roles,zones):
        weights=self._check(code,activation)
        selection=tuple(activation.zones) if zones is None else tuple(zones)
        if len(set(selection))!=len(selection) or any(type(z) is not int or z not in weights for z in selection):
            raise ValueError('local zones must be an authoritative ZAP subset')
        selection=tuple(z for z in activation.zones if z in selection)
        phase_roles=tuple(phase_roles)
        if chart is None:
            if delta is not None:raise ValueError('missing phase chart')
            oriented=code;shift_sha=None
        else:
            if not isinstance(chart,LocalPhaseChart) or delta is None:raise ValueError('phase chart and shift required')
            oriented=chart.orient(code,delta,phase_roles);shift_sha=chart.shift_fingerprint(delta,phase_roles)
        return _RoleReadContext(code.fingerprint,oriented,oriented.fingerprint,shift_sha,_activation_pin(activation),
                                tuple(activation.zones),tuple(activation.weights),selection,weights)

    def read_screened(self,screen,code,activation,*,chart=None,delta=None,
                      phase_roles=ROLES,limit=2,threshold=.2,zones=None):
        """Exact role-only top-k with vectorized interval screening.

        Full coverage and threshold completeness have the same conservative
        meaning as `read`. If no finite supported interval is possible, this
        opt-in path refuses; callers can use ordinary `read` explicitly.
        `qualify_result(result.receipt)` remains required at consumer boundary.
        """
        self._screen_guard(screen)
        threshold=number(threshold,-1,1)
        if limit is not None:integer(limit,1)
        ctx=self._read_context(code,activation,chart,delta,phase_roles,zones)
        if not set(ctx.selection)<=set(screen.zones):raise ValueError('prepared role does not cover the current selected zones')
        return self._score_role(screen,ctx,threshold,limit,{})

    def read_screened_roles(self,screens,code,activation,*,thresholds=None,limits=None,
                            chart=None,delta=None,phase_roles=ROLES,zones=None):
        """One actual cue/ZAP plan, independent prepared role top-k receipts.

        Share only source validation, phase orientation, zone selection and
        a local winner-hash memo within this call. No role scores or ranks are
        bundled, no activation is minted, no query cache survives the batch.
        Qualify every emitted receipt together against the current owner via
        `qualify_results(*batch.receipts, activation=activation)`.
        """
        screens=tuple(screens)
        if not 1<=len(screens)<=3:raise ValueError('one to three distinct prepared roles required')
        for p in screens:self._screen_guard(p)
        if len({p.role for p in screens})!=len(screens):raise ValueError('duplicate prepared role in batch')
        thresholds=(.2,)*len(screens) if thresholds is None else tuple(thresholds)
        limits=(2,)*len(screens) if limits is None else tuple(limits)
        if len(thresholds)!=len(screens) or len(limits)!=len(screens):raise ValueError('one threshold/limit per role')
        thresholds=tuple(number(t,-1,1) for t in thresholds)
        for k in limits:
            if k is not None:integer(k,1)
        ctx=self._read_context(code,activation,chart,delta,phase_roles,zones)
        if any(not set(ctx.selection)<=set(p.zones) for p in screens):raise ValueError('prepared roles do not cover the current selected zones')
        hashes={};out=tuple(self._score_role(p,ctx,t,k,hashes) for p,t,k in zip(screens,thresholds,limits));self._guard()
        stats=BatchRoleStats(tuple(p.role for p in screens),sum(p.logical_bytes for p in screens),1,int(chart is not None),len(hashes),
                             sum(r.receipt.counts.source_fingerprint_bytes for r in out),sum(r.stats.matrix_bytes_read for r in out),
                             sum(r.stats.promotion_bytes_total for r in out),sum(r.stats.rows_exact for r in out),sum(r.stats.matrix_calls for r in out))
        return BatchRoleRead(out,stats)

    def _score_role(self,screen,ctx,threshold,limit,hashes):
        role=screen.role;q=ctx.oriented.fields[role];qn=np.linalg.norm(q);selection=ctx.selection;weights=ctx.weights
        select_pages=[];rank_arrays=[];weight_arrays=[];local_bytes=0;max_err=0.;rows=pth=promotion=promotion_peak=matrix_calls=0
        for block,w in role_runs(screen,selection,weights):
            matrix_calls+=1
            _,_,up,err=role_bounds(block,q);local_bytes+=block.logical_bytes
            if block.storage in ('int8','int16'):
                pb=block.matrix.size*4;promotion+=pb;promotion_peak=max(promotion_peak,pb)
            max_err=max(max_err,float(err.max(initial=0.)));rows+=len(block.pages)
            # Threshold filtering is vectorized; every rejected upper bound
            # is strictly below threshold. No exact page slices are read.
            keep=np.flatnonzero(up>=threshold);pth+=len(block.pages)-len(keep)
            select_pages.extend(block.pages[int(i)] for i in keep)
            rank_arrays.append(np.nextafter(up[keep]*w[keep],np.inf))
            weight_arrays.append(w[keep])
        ranks=np.concatenate(rank_arrays) if rank_arrays else np.empty(0,dtype=np.float64)
        ws=np.concatenate(weight_arrays) if weight_arrays else np.empty(0,dtype=np.float64)
        # Interval order need not match exact tie order. Exact rescoring does.
        order=np.argsort(-ranks,kind='stable') if limit is not None else np.arange(len(ranks))
        admitted=[];prank=rread=bytes_read=0;truncated=False;s=self.bank.layout.slices[role]
        for position,idx in enumerate(order):
            if limit is not None and len(admitted)>=limit and ranks[idx] < admitted[-1][0]*admitted[-1][1]:
                # Sorted upper ranks: every remaining candidate is prunable.
                prank+=len(order)-position;truncated=True;break
            p=select_pages[idx];w=float(ws[idx]);b=p.payload[s]
            score=_cos(q,b,qn);rread+=1;bytes_read+=b.nbytes
            if score<threshold:continue
            fs=[0.]*3;fs[role]=score
            admitted.append((score,w,p,tuple(fs),(0.,0.,0.)))
            if limit is not None:
                admitted.sort(key=_ordered)
                if len(admitted)>limit:
                    admitted.pop();truncated=True
        if limit is None:admitted.sort(key=_ordered)
        # Within this read or explicitly shared role batch, hash a current
        # winner once. No hot-cache reuse across consumer qualifications.
        output=[];receipt_bytes=0
        for score,w,p,fs,ps in admitted:
            if p.key not in hashes:
                hashes[p.key]=(p,p.fingerprint);receipt_bytes+=p.payload.nbytes
            else:
                if hashes[p.key][0] is not p:raise RuntimeError('source page changed within role batch')
            output.append(LocalResonance(p,hashes[p.key][1],fs,ps,score,w))
        hits=tuple(output)
        self._guard();first=self._reads==0
        counts=ReadCounts(rows,len(self._pages) if first else 0,rows,rread,0,bytes_read,0,0,pth,prank,
                          int(first),receipt_bytes)
        self._reads+=1
        covered=set(selection)==set(ctx.activation_zones)
        certified=covered or self._unseen_certificate(selection,ctx.activation_zones,ctx.activation_weights,hits,limit)
        r=ReadResult(ctx.origin_sha,ctx.oriented_sha,ctx.orientation_sha,self.revision,ctx.activation_zones,ctx.activation_weights,
                     selection,(role,),threshold,limit,hits,counts,covered and not truncated,not truncated,certified,self._issuer,ctx.activation_pin)
        self._issued.add(r)
        return ScreenRead(r,ScreenStats(screen.logical_bytes,screen.build_source_bytes,local_bytes,rows,rread,max_err,screen.storage,promotion,promotion_peak,matrix_calls))

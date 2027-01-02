"""R02: optional bounded prepared role screening; native-exact final ranking.

The packed role matrix is an ephemeral read-side view, not a persistent HKB
index. Float64 BLAS approximations only establish a conservative upper bound;
any candidate that could survive is rescored with the stock FP32 cosine.
"""
from __future__ import annotations
from dataclasses import dataclass
import weakref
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

    @property
    def logical_bytes(self):return self.matrix.nbytes+self.native_norms.nbytes


@dataclass(frozen=True, eq=False)
class PreparedRole:
    role: int
    revision: int
    preparation_source_sha: str
    zones: tuple[int,...]
    blocks: tuple[RoleBlock,...]
    logical_bytes: int
    build_source_bytes: int
    issuer: object


@dataclass(frozen=True)
class ScreenStats:
    prepared_bytes: int
    build_source_bytes: int  # one-time setup, not per-query traffic
    matrix_bytes_read: int   # temporary local view, not HKB payload traffic
    rows_screened: int
    rows_exact: int
    max_cos_error_bound: float


@dataclass(frozen=True,eq=False)
class ScreenRead:
    receipt: ReadResult  # issue/qualify through inherited native-owner seam
    stats: ScreenStats


def _gamma(n, unit):
    g=n*unit
    if not 0<=g<1:raise ValueError('unsupported accumulation length')
    return g/(1.-g)


def role_bounds(block: RoleBlock,q):
    """Approximate cosine and conservative interval around stock FP32 result.

    Assumptions: CPU IEEE-754 binary32/binary64 arithmetic, native canonical
    roles of length <=64 and norm in [0.999,1.001] (verified at prepare/read).
    Arbitrary FP32 reduction order costs <=2d+4 multiply/add roundings. The
    product of actual native query and page norms is cached/computed with the
    SAME FP32 operations as recall; its rounding is not approximated. Dot
    absolute error is bounded by (gamma32+gamma64)||q||₂||p||₂ plus a conservative
    allowance for tiny/flush-to-zero products/additions. Division rounding is
    then bounded separately. We only prune using the interval's upper end;
    native exact scores always decide returned ranks. No GPU TF32 claim.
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
    approximate=(block.matrix@q64)/den
    # The matrix's float64 row norms were checked during preparation. A
    # generous 1.001² bound avoids a second abs(matrix) multiplication.
    d=q.size;u32=float(np.finfo(np.float32).eps)/2.;u64=float(np.finfo(np.float64).eps)/2.
    steps=2*d+4
    dot_error=(_gamma(steps,u32)+_gamma(steps,u64))*1.001**2+4.*steps*float(np.finfo(np.float32).tiny)
    err=dot_error/den+u32*(np.abs(approximate)+dot_error/den)+32.*np.finfo(np.float64).eps
    if not np.isfinite(approximate).all() or not np.isfinite(err).all():
        raise ValueError('nonfinite role screen; do not prune')
    return np.clip(approximate,-1.,1.),np.clip(approximate-err,-1.,1.),np.clip(approximate+err,-1.,1.),err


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

    def prepare_role(self,role,code,activation,*,zones=None):
        """Prepare only a currently authorized ZAP zone set, never dormant C."""
        weights=self._check(code,activation)
        if type(role) is not int or role not in (0,1,2):raise ValueError('typed role index')
        selection=tuple(activation.zones) if zones is None else tuple(zones)
        if len(set(selection))!=len(selection) or any(type(z) is not int or z not in weights for z in selection):
            raise ValueError('prepared zones must be an authoritative ZAP subset')
        selection=tuple(sorted(selection))
        for p in self._screens:
            if p.role==role and p.zones==selection:return p
        d=self.bank.layout.roles[role];needed=sum(len(self._buckets.get(z,())) for z in selection)*(d*8+4)
        if self.prepared_bytes+needed>self.max_prepared_bytes:
            raise MemoryError('prepared role exceeds live array byte budget')
        if d>64:raise ValueError('unsupported role width')
        blocks=[];source_bytes=0;s=self.bank.layout.slices[role]
        for z in selection:
            ps=self._buckets.get(z,())
            if not ps:continue
            mat=np.empty((len(ps),d),dtype=np.float64)
            nrm=np.empty(len(ps),dtype=np.float32)
            for i,p in enumerate(ps):
                f=p.payload[s]
                if f.dtype!=np.float32 or not np.isfinite(f).all():raise ValueError('malformed current canonical payload')
                nrm[i]=np.linalg.norm(f);mat[i]=f;source_bytes+=f.nbytes
            n64=np.linalg.norm(mat,axis=1)
            if not np.isfinite(n64).all() or np.any(n64<.999) or np.any(n64>1.001) or not np.isfinite(nrm).all() or np.any(nrm<=1e-12):
                raise ValueError('unsupported canonical norms')
            blocks.append(RoleBlock(z,ps,_f64(mat),frozen(nrm)))
        prepared=PreparedRole(role,self.revision,code.fingerprint,selection,tuple(blocks),sum(b.logical_bytes for b in blocks),source_bytes,self._issuer)
        assert prepared.logical_bytes==needed
        self._guard();self._screens.add(prepared)
        return prepared

    def _screen_guard(self,screen):
        self._guard()
        if not isinstance(screen,PreparedRole) or screen not in self._screens or screen.issuer is not self._issuer or screen.revision!=self.revision:
            raise ValueError('foreign or stale prepared role')

    def read_screened(self,screen,code,activation,*,chart=None,delta=None,
                      phase_roles=ROLES,limit=2,threshold=.2,zones=None):
        """Exact role-only top-k with vectorized interval screening.

        Full coverage and threshold completeness have the same conservative
        meaning as `read`. If no finite supported interval is possible, this
        opt-in path refuses; callers can use ordinary `read` explicitly.
        `qualify_result(result.receipt)` remains required at consumer boundary.
        """
        self._screen_guard(screen);weights=self._check(code,activation)
        threshold=number(threshold,-1,1)
        if limit is not None:integer(limit,1)
        selection=tuple(activation.zones) if zones is None else tuple(zones)
        if len(set(selection))!=len(selection) or any(type(z) is not int or z not in weights for z in selection):
            raise ValueError('local zones must be an authoritative ZAP subset')
        selection=tuple(z for z in activation.zones if z in selection)
        if not set(selection)<=set(screen.zones):
            raise ValueError('prepared role does not cover the current selected zones')
        phase_roles=tuple(phase_roles)
        if chart is None:
            if delta is not None:raise ValueError('missing phase chart')
            oriented=code;shift_sha=None
        else:
            if not isinstance(chart,LocalPhaseChart) or delta is None:raise ValueError('phase chart and shift required')
            oriented=chart.orient(code,delta,phase_roles);shift_sha=chart.shift_fingerprint(delta,phase_roles)
        role=screen.role;q=oriented.fields[role];qn=np.linalg.norm(q)
        select_pages=[];rank_arrays=[];weight_arrays=[];local_bytes=0;max_err=0.;rows=pth=0
        for block in screen.blocks:
            if block.zone not in selection:continue
            _,_,up,err=role_bounds(block,q);local_bytes+=block.logical_bytes
            max_err=max(max_err,float(err.max(initial=0.)));rows+=len(block.pages)
            w=weights[block.zone]
            # Threshold filtering is vectorized; every rejected upper bound
            # is strictly below threshold. No exact page slices are read.
            keep=np.flatnonzero(up>=threshold);pth+=len(block.pages)-len(keep)
            select_pages.extend(block.pages[int(i)] for i in keep)
            rank_arrays.append(np.nextafter(up[keep]*w,np.inf))
            weight_arrays.append(np.full(len(keep),w,dtype=np.float64))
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
        hits=tuple(LocalResonance(p,p.fingerprint,fs,ps,score,w) for score,w,p,fs,ps in admitted)
        self._guard();first=self._reads==0
        counts=ReadCounts(rows,len(self._pages) if first else 0,rows,rread,0,bytes_read,0,0,pth,prank,
                          int(first),sum(h.page.payload.nbytes for h in hits))
        self._reads+=1
        covered=set(selection)==set(activation.zones)
        certified=covered or self._unseen_certificate(selection,tuple(activation.zones),tuple(activation.weights),hits,limit)
        r=ReadResult(code.fingerprint,oriented.fingerprint,shift_sha,self.revision,tuple(activation.zones),tuple(activation.weights),
                     selection,(role,),threshold,limit,hits,counts,covered and not truncated,not truncated,certified,self._issuer,_activation_pin(activation))
        self._issued.add(r)
        return ScreenRead(r,ScreenStats(screen.logical_bytes,screen.build_source_bytes,local_bytes,rows,rread,max_err))

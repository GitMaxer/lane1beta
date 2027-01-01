"""Detached fixed-width temporal-relational readout. Not a native decoder hook.

Every encoding consumes the same chronological per-zone 64D grounded tape.
No target, external answer, GOA choice, vocabulary, or decoder score enters.
Role/context are declared OBSERVATIONS only; never inferred from target.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

D=64
ROLE_NAMES=('object','relation','context','object×relation','object×context','relation×context')
METHODS=('sum_unit','sum_raw','sum_kernel','bin4','moment4','role_context','role_shuffle','random4','directed_local','static_local')

@dataclass(frozen=True)
class Tape:
    x:np.ndarray # [ticks,zones,64], actual grounded per-tick afferent (mass*ff)
    role:np.ndarray # [ticks,zones], -1 absent/fallback, 0..5 direct observed lane role
    ticks:tuple[int,...]
    ca3:float|None=None # optional externally observed signed scalar projection, not hash
    def __post_init__(self):
        x=np.asarray(self.x,dtype=np.float64);r=np.asarray(self.role)
        if x.ndim!=3 or x.shape[-1]!=D or not x.shape[0] or not x.shape[1] or r.shape!=x.shape[:2] or r.dtype.kind not in 'iu':raise ValueError('bad tape shape/type')
        if not np.isfinite(x).all() or np.any((r< -1)|(r>=len(ROLE_NAMES))):raise ValueError('bad physical value or role')
        if len(self.ticks)!=len(x) or any(type(t)!=int for t in self.ticks) or any(b!=a+1 for a,b in zip(self.ticks,self.ticks[1:])):raise ValueError('nonconsecutive physical ticks')
        if self.ca3 is not None and (not np.isfinite(self.ca3) or abs(self.ca3)>1):raise ValueError('CA3 projection outside fixed [-1,1]')
        xc=np.frombuffer(np.ascontiguousarray(x,dtype=np.float64).tobytes(),dtype=np.float64).reshape(x.shape);rc=np.frombuffer(np.ascontiguousarray(r,dtype=np.int8).tobytes(),dtype=np.int8).reshape(r.shape)
        object.__setattr__(self,'x',xc);object.__setattr__(self,'role',rc)

@lru_cache(maxsize=32)
def _temporal_bank(t):
    n=int(t);u=(2*np.arange(n)+1)/n-1
    p=np.array([np.ones(n),u,1.5*u*u-.5,2.5*u**3-1.5*u])
    q=p/np.maximum(np.abs(p).max(axis=1,keepdims=True),1e-12);q.setflags(write=False);return q

@lru_cache(maxsize=32)
def _permutation(seed):
    p=np.random.default_rng(seed).permutation(D);p.setflags(write=False);return p

@lru_cache(maxsize=128)
def _random_gates(t,z,seed):
    g=np.random.default_rng(seed+17).choice([-1.,1.],size=(t,z,4));g[:,:,0]=1.;g.setflags(write=False);return g

def _role_coeff(r,kind):
    # Role coding never identifies a fact. Absent/source fallback gets zero.
    a=np.array([1.,-1.,0.,.5,.5,-.5])
    if kind=='shuffle':a=a[[2,4,0,5,1,3]]
    return np.where(r==-1,0.,a[r.clip(0)])

def encode(tape:Tape,method:str,seed:int=719)->np.ndarray:
    """All outputs are 64D. Linear family 64*T*Z products + reduction;
    pair family adds exactly 2*32*T*Z local products. No learned parameters.
    Sum-unit is the same normalized-sum math up to a shared fixed permutation.
    Sum-kernel executes the same dense contraction as the other linear arms.
    """
    if method not in METHODS:raise ValueError('unknown method')
    x=tape.x;t,z,d=x.shape;n=t*z
    tmp=_temporal_bank(t)
    # A common exact index permutation for all methods, no learned map.
    # Using 4 interleaved partitions means 64 total output coords and no
    # hidden full-width bank concatenation. Sum uses the same permutation.
    p=_permutation(seed)
    xp=x[:,:,p].reshape(t,z,4,16)
    if method=='sum_unit' or method=='sum_raw':
        out=xp.sum((0,1)).reshape(D)/n
        if method=='sum_unit':out=out/max(float(np.linalg.norm(out)),1e-12)
        return out
    if method=='bin4':
        phase=np.minimum((4*np.arange(t))//t,3)
        gates=(np.arange(4)[None,:]==phase[:,None]).astype(float)*4/t
        out=np.einsum('tzgi,tg->gi',xp,gates).ravel()/z
        return out
    if method=='sum_kernel':
        gates=np.ones((t,z,4))
    elif method=='moment4':
        gates=np.broadcast_to(tmp.T[:,None,:],(t,z,4))
    elif method in ('role_context','role_shuffle'):
        c=_role_coeff(tape.role,'shuffle' if method=='role_shuffle' else 'fixed')
        ctx=1. if tape.ca3 is None else float(tape.ca3)
        # Preserve unmodulated DC and signed temporal moment, local role
        # contrast and context-conditioned directed moment. CA3 absent is
        # explicitly neutral, not synthesized from fingerprint.
        gates=np.stack([np.ones((t,z)),np.broadcast_to(tmp[1,:,None],(t,z)),c,np.broadcast_to(ctx*tmp[1,:,None],(t,z))],axis=2)
    elif method=='random4':
        gates=_random_gates(t,z,seed)
    else:
        # Directed local dendritic coincidence, same 64D and same extra
        # work for static pair sham. Two pairs (32 dims) carry signed
        # lagged chirality; DC and linear moment retain remaining 32 dims.
        # Division by one amplitude scale makes bilinear branch homogeneous
        # of degree one, preserving a global amplitude factor.
        xp=xp.copy();a=xp[:,:,2:,:].copy()
        if method=='directed_local':
            prev=np.concatenate([np.zeros_like(a[:1]),a[:-1]],axis=0)
        else:
            # Static local comparison: same products, no temporal lag. Use
            # an opposite within-slot spatial shift, not identical terms.
            prev=np.roll(a,2,axis=-1)
        scale=max(float(np.abs(x).max()),1e-12)
        xp[:,:,2:,:]=(a*np.roll(prev,1,axis=-1)-prev*np.roll(a,1,axis=-1))/scale
        gates=np.broadcast_to(np.stack([tmp[0],tmp[1],tmp[0],tmp[0]],axis=1)[:,None,:],(t,z,4))
    return np.einsum('tzgi,tzg->gi',xp,gates).ravel()/n

def project_ca3(raw:np.ndarray,axis:np.ndarray)->float:
    """Optional signed projection of an actual observed 64D CA3 vector.
    Caller must provide a fixed/FIT-only axis with explicit provenance;
    receipt fingerprints are not vectors. This does not select a token.
    """
    v=np.asarray(raw,dtype=float);a=np.asarray(axis,dtype=float)
    if v.shape!=(D,) or a.shape!=(D,) or not np.isfinite(v).all() or not np.isfinite(a).all():raise ValueError('actual finite CA3 and context axis required')
    n=float(np.linalg.norm(v)*np.linalg.norm(a))
    if not n>1e-12:raise ValueError('zero CA3/axis has no context direction')
    return float(np.clip(np.dot(v,a)/n,-1.,1.))

def reverse_half(tape:Tape)->Tape:
    """Offline array-order diagnostic only. Never a physical counterfactual."""
    n=len(tape.ticks);h=n//2
    idx=np.r_[np.arange(h),np.arange(n-1,h-1,-1)]
    return Tape(tape.x[idx],tape.role[idx],tape.ticks,tape.ca3)

def unit_work(t,z,method):
    # Kernel FLOPs only; gate materialization, indexing, normalizations and
    # memory overhead excluded. Equal within linear and pair groups; native
    # sum may skip multiplications. Report honest measured wall too.
    base=D*t*z;extra=2*32*t*z if method in ('directed_local','static_local') else 0
    return {'products':(0 if method in ('sum_unit','sum_raw') else base+extra),'reduction_adds':D*(t*z-1),'pair_subtracts':32*t*z if extra else 0,'normalized_sum_extra':method=='sum_unit'}

class MomentStream:
    """One-window ordered accumulation, no full [T,Z,64] tape retained.

    Call once per completed real frame in physical tick order. This method
    only consumes numeric grounded vectors; the upstream immutable provenance
    receipt retains source and acquisition authority. finish() is not native
    Window.finish and never calls a decoder or advances a physical clock.
    """
    def __init__(self,total_ticks:int,zones:int,start_tick:int,seed:int=719):
        if any(type(x) is not int for x in (total_ticks,zones,start_tick)) or not 1<=total_ticks<=16 or not 1<=zones<=64 or start_tick<0:
            raise ValueError('bounded positive one-window geometry required')
        self.total_ticks=total_ticks;self.zones=zones;self.start_tick=start_tick;self.count=0;self.closed=False
        self._acc=np.zeros((4,16),dtype=np.float64)
        self._bank=_temporal_bank(total_ticks);self._perm=_permutation(seed)
    def add(self,tick:int,frame:np.ndarray):
        if self.closed or self.count>=self.total_ticks or type(tick) is not int or tick!=self.start_tick+self.count+1:raise ValueError('stale, duplicate or wrong physical tick')
        x=np.asarray(frame,dtype=np.float64)
        if x.shape!=(self.zones,64) or not np.isfinite(x).all():raise ValueError('invalid observed frame')
        # Explicit canonical t,z order; first contribution assigned rather
        # than summing with 0. No result or decision is read at the boundary.
        for z in range(self.zones):
            v=x[z,self._perm].reshape(4,16)*self._bank[:,self.count,None]
            if self.count==0 and z==0:self._acc[:]=v
            else:self._acc+=v
        self.count+=1
    def finish(self)->np.ndarray:
        if self.closed or self.count!=self.total_ticks:raise ValueError('incomplete or closed window')
        self.closed=True
        return self._acc.ravel().copy()/(self.total_ticks*self.zones)
    def storage(self):
        # Numeric payload only. The coefficient bank and index permutation
        # are immutable process-shared tables, not per-window state.
        return {'window_accumulator_bytes':int(self._acc.nbytes),
                'shared_table_bytes':int(self._bank.nbytes+self._perm.nbytes),
                'batch_tape_bytes':int(self.total_ticks*self.zones*64*8),
                'transient_one_zone_product_bytes':64*8}

def stream_moment(tape:Tape,seed:int=719):
    s=MomentStream(len(tape.ticks),tape.x.shape[1],tape.ticks[0]-1,seed)
    for tick,x in zip(tape.ticks,tape.x,strict=True):s.add(tick,x)
    return s.finish(),s.storage()

def batch_moment_reference(tape:Tape,seed:int=719)->np.ndarray:
    """Independent materialized batch reference with canonical t,z summation.
    Optimized np.einsum can reorder floating-point summation; compare that
    separate path numerically, not pretend it is bitwise identical.
    """
    t,z,_=tape.x.shape
    terms=tape.x[:,:,_permutation(seed)].reshape(t,z,4,16)*_temporal_bank(t).T[:,None,:,None]
    acc=terms[0,0].copy()
    for i in range(t):
        for j in range(z):
            if i or j:acc+=terms[i,j]
    return acc.ravel()/(t*z)

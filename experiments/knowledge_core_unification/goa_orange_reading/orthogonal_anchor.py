"""R22 outward orthogonal residual anchor upper bound, exact native scores."""
from __future__ import annotations
from dataclasses import dataclass
import math,time
import numpy as np
from .repeated_interaction import (RepeatedInteractionSession,SequenceBatch,AnchorBlock,_DeltaQuery,
   U32,U64,TINY32,delta_query,anchor_upper)
from .role_screen import _gamma
from .multi_screen import _upper_norm64

def up(x):return np.nextafter(x,np.inf)
def down(x):return np.nextafter(x,-np.inf)

@dataclass(frozen=True,eq=False)
class OrthogonalQuery:
    chord:_DeltaQuery
    t:float
    a2_lower:float
    a2_upper:float
    residual_norm_upper:float
    residual_parallel_upper:float
    valid:bool
    fallback:str|None
    work_bytes:int
    @property
    def relative_delta(self):return self.chord.relative_delta

@dataclass(frozen=True,eq=False)
class OrthogonalBatch:
    items:tuple
    anchor_retained_bytes:int
    validation_cpu_ms:float
    qualification_censuses:int
    qualification_mode:str
    qualification_cpu_ms:float
    qualification_source_bytes:int
    orthogonal_contexts:int
    fallback_contexts:int
    orthogonal_rows:int
    fallback_rows:int
    orthogonal_query_work_bytes:int
    orthogonal_bound_cpu_ms:float
    orthogonal_context_cpu_ms:float

def orthogonal_query(anchor,q):
    c=delta_query(anchor,q);d=c.query.size
    def fallback(reason,work=0):return OrthogonalQuery(c,0.,0.,0.,0.,0.,False,reason,work)
    a=anchor.query.astype(np.float64);x=c.query.astype(np.float64);work=a.nbytes+x.nbytes
    norm2=float(np.dot(a,a));cross=float(np.dot(a,x));g=float(up(_gamma(2*d+4,U64)))
    # Both vectors are exact promoted FP32. Multiplication and accumulation
    # errors bounded by gamma, with conservative norm products.
    aerr=float(up(g*float(up(anchor.query_norm64*anchor.query_norm64))))
    a2l=max(0.,float(down(norm2-aerr)));a2u=float(up(norm2+aerr))
    if not math.isfinite(a2u)or a2l<1e-24:return fallback('degenerate anchor norm',work)
    t=cross/norm2
    if not math.isfinite(t)or abs(t)>1e6:return fallback('unsupported projection coefficient',work)
    # q = t*a + r defines true r for the chosen representable FP64 t.
    # Bound actual computed residual vector's FP64 multiply/subtract error.
    r=x-t*a;work+=3*r.nbytes
    try:rn=2.*float(_upper_norm64(r*.5))
    except ValueError:return fallback('unsupported residual norm',work)
    residual_err=float(up(float(up(_gamma(4,U64)))*float(up(c.norm64+float(up(abs(t)*anchor.query_norm64))))))
    rn=float(up(rn+residual_err))
    # Outward interval for r·a = cross_true - t*a2_true. This leakage
    # explicitly accounts for t being a rounded, not exact projection.
    derr=float(up(g*float(up(c.norm64*anchor.query_norm64))))
    dl=float(down(cross-derr));du=float(up(cross+derr))
    tl=float(down(t*(a2l if t>=0 else a2u)));tu=float(up(t*(a2u if t>=0 else a2l)))
    parallel=max(abs(float(down(dl-tu))),abs(float(up(du-tl))))
    if not all(math.isfinite(v)for v in(rn,parallel,a2l,a2u)):return fallback('unsafe projection interval',work)
    return OrthogonalQuery(c,t,a2l,a2u,rn,parallel,True,None,work)

def orthogonal_upper(anchor,ctx,a=0,e=None):
    """Native FP32 cosine upper using outward raw dot and spherical residual.

    Every retained source raw dot is exact stock FP32, not exact real.
    A valid prior projection bounds the perpendicular source norm;
    current final score is never approximated by this interval.
    """
    if not isinstance(ctx,OrthogonalQuery)or ctx.chord.anchor is not anchor:raise ValueError('orthogonal anchor context mismatch')
    if not ctx.valid:raise ValueError('orthogonal certificate unavailable')
    e=len(anchor.raw_dot32)if e is None else e
    if type(a)is not int or type(e)is not int or not 0<=a<=e<=len(anchor.raw_dot32):raise ValueError('invalid selected anchor row range')
    c=ctx.chord;n32=anchor.norm32[a:e];den32=n32*c.norm32
    if den32.dtype!=np.float32 or not np.isfinite(den32).all():raise ValueError('unsafe current stock norm product')
    valid=den32>1e-12
    if not valid.any():return np.zeros(e-a,np.float64),n32.nbytes
    d=anchor.query.size;g=float(up(_gamma(2*d+4,U32)));pn=anchor.norm64[a:e];dot=anchor.raw_dot32[a:e].astype(np.float64)
    if np.any(~np.isfinite(pn))or np.any(pn<0.):raise ValueError('unsafe source norm interval')
    # Dot errors include any native FP32 underflow; upward arithmetic.
    under=8.*(2*d+4)*TINY32
    ea=up(up(g*up(pn*anchor.query_norm64))+under);eq=up(up(g*up(pn*c.norm64))+under)
    ablo=np.maximum(0.,down(np.abs(dot)-ea));abhi=up(np.abs(dot)+ea)
    # p_perp = p - (a·p)/||a||² * a, hence
    # ||p_perp||² = ||p||² - (a·p)²/||a||².
    # Lower quotient from ablo² and upper ||a||², subtract outward.
    lowproj=np.maximum(0.,down(np.maximum(0.,down(ablo*ablo))/ctx.a2_upper))
    perp=up(np.sqrt(np.maximum(0.,up(up(pn*pn)-lowproj))))
    s=up(abhi/ctx.a2_lower)
    # q·p = t*(a·p) + r·p_perp + s*(r·a).
    # All summands bounded for both signs of t and any sign of leakage.
    raw=up(ctx.t*dot);raw=up(raw+up(abs(ctx.t)*ea))
    raw=up(raw+up(ctx.residual_norm_upper*perp))
    raw=up(raw+up(ctx.residual_parallel_upper*s));raw=up(raw+eq)
    den=np.where(valid,den32.astype(np.float64),1.)
    # Native division error: true current raw dot magnitude is bounded by
    # q_norm_upper*p_norm_upper + stock dot error, independent of raw upper.
    mag=up(up(pn*c.norm64)+eq)
    u=up(up(up(raw/den)+up(U32*up(mag/den)))+8*TINY32)
    u=np.where(valid,u,0.)
    if np.any(~np.isfinite(u)):raise ValueError('unsafe orthogonal native cosine interval')
    return np.clip(u,-1.,1.),(e-a)*16

class OrthogonalAnchorSession(RepeatedInteractionSession):
    """Same R20 retained source arrays and live exact receipt contract."""
    def __init__(self,bank,*,max_anchor_bytes,mode='orthogonal'):
        super().__init__(bank,max_anchor_bytes=max_anchor_bytes)
        if mode not in ('orthogonal','minimum'):raise ValueError('explicit orthogonal bound mode')
        self.mode=mode
    def _query_certificate(self,anchor,query):
        st=time.process_time_ns();c=orthogonal_query(anchor,query);z=self._orth_stats;z['contexts']+=1;z['fallback_contexts']+=int(not c.valid);z['work_bytes']+=c.work_bytes;z['context_cpu']+=(time.process_time_ns()-st)/1e6
        return c
    def _anchor_bound(self,anchor,context,a,e):
        st=time.process_time_ns();z=self._orth_stats
        if not context.valid:
            z['fallback_rows']+=e-a;u,lb=anchor_upper(anchor,context.chord,a,e)
        else:
            try:u,lb=orthogonal_upper(anchor,context,a,e)
            except ValueError:
                # A failed orthogonal interval cannot authorize pruning.
                # R20's independent verified chord is the only fallback.
                z['fallback_rows']+=e-a;u,lb=anchor_upper(anchor,context.chord,a,e)
            else:
                z['rows']+=e-a
                if self.mode=='minimum':
                    v,b=anchor_upper(anchor,context.chord,a,e);u=np.minimum(u,v);lb+=b
        z['bound_cpu']+=(time.process_time_ns()-st)/1e6;return u,lb
    def read_sequence(self,requests,*,grouped_qualification=False):
        if hasattr(self,'_orth_stats'):raise RuntimeError('caller serialization required')
        z=dict(contexts=0,fallback_contexts=0,rows=0,fallback_rows=0,work_bytes=0,bound_cpu=0.,context_cpu=0.)
        self._orth_stats=z
        try:b=super().read_sequence(requests,grouped_qualification=grouped_qualification)
        finally:del self._orth_stats
        return OrthogonalBatch(b.items,b.anchor_retained_bytes,b.validation_cpu_ms,b.qualification_censuses,b.qualification_mode,b.qualification_cpu_ms,
          b.qualification_source_bytes,z['contexts'],z['fallback_contexts'],z['rows'],z['fallback_rows'],z['work_bytes'],z['bound_cpu'],z['context_cpu'])

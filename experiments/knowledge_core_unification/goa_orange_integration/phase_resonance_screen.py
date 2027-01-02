"""Experimental packed phase prefix archive and exact source top-k fallback."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from .phase_arc_geometry import TAU,TURN_PAD,SCORE_PAD,_cos_interval,_circle_box_arcs

def _phases(turns):
    p=np.asarray(turns)
    if p.ndim!=2 or not 1<=p.shape[0]<=65536 or not 2<=p.shape[1]<=256 or p.shape[1]%2:raise ValueError('bounded even phase archive')
    p=np.asarray(p,dtype=np.float64)
    if not np.isfinite(p).all()or(np.abs(p)>1e6).any():raise ValueError('bounded observed phases')
    p=np.remainder(p,1.);return np.where(p>=1.,0.,p)

def _nibbles(p,mode):
    if mode=='phase':
        codes=np.minimum(4095,np.floor(p*4096).astype(np.int64))
        return tuple(((codes>>shift)&15).astype(np.uint8)for shift in (8,4,0))
    if mode not in ('box','circle_box'):raise ValueError('known archive coding')
    x=np.minimum(63,np.maximum(0,np.floor((np.cos(TAU*p)+1)*32).astype(np.int64)))
    y=np.minimum(63,np.maximum(0,np.floor((np.sin(TAU*p)+1)*32).astype(np.int64)))
    return tuple((((x>>shift)&3)<<2|((y>>shift)&3)).astype(np.uint8)for shift in (4,2,0))

def _pack_rows(v):return (v[:,::2]<<4)|v[:,1::2]
def _unpack_rows(v):
    out=np.empty((len(v),2*v.shape[1]),dtype=np.int64);out[:,::2]=v>>4;out[:,1::2]=v&15;return out

@dataclass(frozen=True)
class PhaseArchive:
    mode:str
    rows:int
    planes:int
    tiers:tuple=field(compare=False)
    source_sha:str
    execution_permitted:bool=field(default=False,init=False)
    def __post_init__(self):
        if self.mode not in ('phase','box','circle_box')or type(self.rows)is not int or not 1<=self.rows<=65536 or type(self.planes)is not int or not 2<=self.planes<=256 or self.planes%2 or type(self.tiers)is not tuple or len(self.tiers)!=3 or type(self.source_sha)is not str or len(self.source_sha)!=64:raise ValueError('bounded phase archive inventory')
        frozen=[]
        for t in self.tiers:
            if type(t)is not np.ndarray or t.dtype!=np.uint8 or t.shape!=(self.rows,self.planes//2):raise ValueError('typed packed prefix tier')
            frozen.append(np.frombuffer(t.tobytes(),dtype=np.uint8).reshape(t.shape))
        object.__setattr__(self,'tiers',tuple(frozen))
    @property
    def numeric_nbytes(self):return sum(t.nbytes for t in self.tiers)

def build_phase_archive(turns,mode):
    p=_phases(turns);sha=sha256(np.asarray(p.shape,dtype='<i8').tobytes()+p.astype('<f8',copy=False).tobytes()).hexdigest()
    tiers=tuple(_pack_rows(v)for v in _nibbles(p,mode))
    return PhaseArchive(mode,*p.shape,tiers,sha)

@dataclass(frozen=True)
class PhaseScreenResult:
    status:str
    indices:tuple
    scores:tuple
    surviving_by_tier:tuple
    packed_bytes:int
    verification_bytes:int
    exact_rows:int
    exact_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def _phase_bounds(q,codes,bits):
    L=1<<bits
    lo,hi=_cos_interval(q[None]-(codes+.5)/L,np.full(codes.shape,.5/L+2*TURN_PAD))
    return np.maximum(-1.,lo.mean(-1)-SCORE_PAD),np.minimum(1.,hi.mean(-1)+SCORE_PAD)

def _box_bounds(q,x,y,bits,exact_circle):
    L=1<<bits
    if not exact_circle:
        u=np.cos(TAU*q);v=np.sin(TAU*q)
        lx=np.maximum(-1.,2*x/L-1-SCORE_PAD);hx=np.minimum(1.,2*(x+1)/L-1+SCORE_PAD)
        ly=np.maximum(-1.,2*y/L-1-SCORE_PAD);hy=np.minimum(1.,2*(y+1)/L-1+SCORE_PAD)
        lo=np.maximum(-1.,np.minimum(lx*u,hx*u)+np.minimum(ly*v,hy*v))
        hi=np.minimum(1.,np.maximum(lx*u,hx*u)+np.maximum(ly*v,hy*v))
    else:
        lo=np.empty(x.shape);hi=np.empty(x.shape);keys=x*L+y
        for key in np.unique(keys):
            row,col=np.nonzero(keys==key);arcs=np.asarray(_circle_box_arcs(int(key)//L,int(key)%L,L))
            a,b=_cos_interval(q[col,None]-arcs[None,:,0],arcs[None,:,1])
            lo[row,col]=a.min(-1);hi[row,col]=b.max(-1)
    return np.maximum(-1.,lo.mean(-1)-SCORE_PAD),np.minimum(1.,hi.mean(-1)+SCORE_PAD)

def exact_phase_screen(archive,query,read_exact,*,source_sha,k=5,max_tiers=3,max_exact_rows=65536):
    if type(archive)is not PhaseArchive or source_sha!=archive.source_sha or not callable(read_exact)or type(k)is not int or not 1<=k<=archive.rows or type(max_tiers)is not int or not 1<=max_tiers<=3 or type(max_exact_rows)is not int or not 0<=max_exact_rows<=65536:raise ValueError('bounded explicit phase screen policy')
    q=np.asarray(query,dtype=np.float64)
    if q.shape!=(archive.planes,)or not np.isfinite(q).all()or(np.abs(q)>1e6).any():raise ValueError('bounded observed query')
    q=np.remainder(q,1.)
    ids=np.arange(archive.rows);x=np.zeros((len(ids),archive.planes),dtype=np.int64);y=x.copy();packed=0;counts=[]
    for tier in range(max_tiers):
        packed+=len(ids)*archive.planes//2
        nib=_unpack_rows(archive.tiers[tier][ids])
        if archive.mode=='phase':
            x=x*16+nib;lo,hi=_phase_bounds(q,x,4*(tier+1))
        else:
            x=x*4+(nib>>2);y=y*4+(nib&3);lo,hi=_box_bounds(q,x,y,2*(tier+1),archive.mode=='circle_box')
        threshold=np.partition(lo,len(lo)-k)[len(lo)-k]
        keep=hi>=threshold;ids=ids[keep];x=x[keep];y=y[keep];counts.append(len(ids))
        if len(ids)==k:break
    if len(ids)>max_exact_rows:return PhaseScreenResult('exact_budget_refused',(),(),tuple(counts),packed,0,0,0)
    # Exact supplied source read; compare surviving rows against the entire
    # stored code. This is not a freshness proof for pruned rows, which
    # require the caller's frozen archive contract.
    phase=_phases(read_exact(tuple(map(int,ids))))
    if phase.shape!=(len(ids),archive.planes):raise ValueError('exact source returned wrong rows')
    verification=0
    for tier,v in enumerate(_nibbles(phase,archive.mode)):
        verification+=len(ids)*archive.planes//2
        if not np.array_equal(_pack_rows(v),archive.tiers[tier][ids]):raise ValueError('surviving exact source disagrees with archive')
    score=np.mean(np.cos(TAU*(phase-q[None])),axis=-1);order=np.lexsort((ids,-score))[:k]
    return PhaseScreenResult('exact_candidate_set',tuple(map(int,ids[order])),tuple(map(float,score[order])),tuple(counts),packed,verification,len(ids),phase.nbytes)

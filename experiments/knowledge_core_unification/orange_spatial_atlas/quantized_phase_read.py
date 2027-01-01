"""A32 compact angular table and conservative full-vocabulary shortlist.

Each candidate has a deterministic circular phase quantization error;
normalized score deviation <= chord bound plus conservative FP32 rounding
allowance. The shortlist includes every candidate that could be top two.
Exact source rows rerank it. No token target, no source authorization.
"""
from dataclasses import dataclass
import numpy as np
from .lazy_phase_source import CanonicalPhaseSource
from .role_binding import RoleBinding
from .lazy_candidate_read import CandidateResult,stream_top,_unit

@dataclass(frozen=True,init=False,eq=False)
class AngularCode:
    source_pin:str
    codes:np.ndarray
    lut:np.ndarray
    bits:int

    def __init__(self,source,bits):
        if type(source)is not CanonicalPhaseSource or type(bits)is not int or bits not in (8,16):
            raise ValueError("canonical source and 8/16bits")
        levels=1<<bits;dtype=np.dtype("u1"if bits==8 else "<u2");a=np.empty((source.vocab_size,source.width),dtype=dtype)
        for start in range(0,len(a),512):
            z=source.rows(np.arange(start,min(start+512,len(a))))
            a[start:start+len(z)]=(np.rint(np.angle(z)*(levels/(2*np.pi))).astype(np.int64)%levels).astype(dtype)
        theta=np.arange(levels,dtype=float)*2*np.pi/levels
        lut=np.stack((np.cos(theta),np.sin(theta)),axis=-1).astype("<f4")
        object.__setattr__(self,"source_pin",source.pin);object.__setattr__(self,"codes",np.frombuffer(a.tobytes(),dtype=dtype).reshape(a.shape))
        object.__setattr__(self,"lut",np.frombuffer(lut.tobytes(),dtype="<f4").reshape(lut.shape));object.__setattr__(self,"bits",bits)

    @property
    def memory_bytes(self):return self.codes.nbytes+self.lut.nbytes

    def bound(self,width):
        if type(width)is not int or width not in (64,256,512)or width>self.codes.shape[1]*2:raise ValueError("prefix width")
        # Angles rounded to nearest of M, chord <=2 sin(pi/(2M)).
        # 8*n*eps allowance exceeds standard dot/norm/cast FP32 gamma_n
        # under finite normal arithmetic (n<=512), also cushions LUT error.
        return float(2*np.sin(np.pi/(2*(1<<self.bits)))+8*width*np.finfo(np.float32).eps)


def certified_top(source,code,queries,*,width=512,chunk=1024,tol=1e-6,max_union=4096):
    if (type(source)is not CanonicalPhaseSource or type(code)is not AngularCode or source.pin!=code.source_pin or
        type(chunk)is not int or not 1<=chunk<=4096 or type(max_union)is not int or not 2<=max_union<=65536 or not np.isfinite(tol)or tol<0):
        raise ValueError("current code/source and bounded shortlist")
    bound=code.bound(width);z=np.asarray(queries,dtype=float)
    if z.ndim!=2 or len(z)==0 or len(z)>1024 or z.shape[1]!=width or not np.isfinite(z).all()or np.any(np.linalg.norm(z,axis=1)<=1e-12):
        raise ValueError("bounded finite nonzero query matrix")
    q=_unit(z);s=np.empty((len(q),source.vocab_size),np.float32)
    for start in range(0,source.vocab_size,chunk):
        a=code.codes[start:start+chunk,:width//2];t=code.lut[a].reshape(len(a),width)
        s[:,start:start+len(a)]=q@_unit(t).T
    # If two approximate leaders at >= approx second, their exact scores are
    # >= approx second-bound. Any candidate below approx second-2bound
    # cannot be in exact top two. Extra tol ensures tie boundary inclusive.
    second=np.partition(s,-2,axis=1)[:,-2]
    selected=[np.flatnonzero(row>=float(v)-2*bound-tol)for row,v in zip(s,second)]
    union=np.unique(np.concatenate(selected))
    stats=dict(bound=bound,mean_shortlist=float(np.mean([len(x)for x in selected])),max_shortlist=max(map(len,selected)),union=len(union),
               approximate_score_bytes=s.nbytes,shortlist_fallback=False)
    if len(union)>max_union:
        stats["shortlist_fallback"]=True
        return stream_top(source,z,width=width,chunk=chunk,direct_prefix=True,tol=tol),stats
    exact=_unit(RoleBinding.real(source.rows(union,view_width=width)))
    scores=q@exact.T
    winner=[];score=[];margin=[]
    for i,ids in enumerate(selected):
        js=np.searchsorted(union,ids);v=scores[i,js];j=int(v.argmax());best=v[j];runner=np.partition(v,-2)[-2]
        winner.append(ids[j]);score.append(best);margin.append(best-runner)
    m=np.asarray(margin,dtype=np.float32);w=np.asarray(winner,dtype=np.int64);v=np.asarray(score,dtype=np.float32)
    # Near exact ambiguity threshold or numerically tied winner, use exact
    # source competition instead of relying on shortlist BLAS roundoff.
    near=m<=tol+8*width*np.finfo(np.float32).eps
    stats["near_tie_fallback"]=int(near.sum())
    if near.any():
        r=stream_top(source,z[near],width=width,chunk=chunk,direct_prefix=True,tol=tol)
        w[near]=r.winner;v[near]=r.score;m[near]=r.margin
    return CandidateResult(w,v,m,m>tol),stats

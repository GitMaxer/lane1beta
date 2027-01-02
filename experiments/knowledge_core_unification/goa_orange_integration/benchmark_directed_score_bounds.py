"""Independent controlled target cells and actual numeric directed score checks."""
import json,time,statistics
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .contrastive_orientation import ContrastiveOrientation
from .triangular_facet_geometry import triangular_envelope
from .directed_score_bounds import PreparedDirectedScore
from .fast_directed_score_bounds import fast_bounds

def model(mode,D,rng):
    if mode=='raw_diagonal':w=rng.uniform(0,4,D)
    elif mode=='cross_diagonal':w=np.r_[rng.normal(size=D),rng.uniform(0,4,D)]
    else:w=np.r_[rng.normal(size=D*D),rng.uniform(0,4,D)]
    w[-1]=0.;w[-2]=1e-14
    return ContrastiveOrientation(mode,'a','b',D,tuple(map(float,w)),.01,1,True)

def strict(lo,hi):
    lo=np.asarray(lo);hi=np.asarray(hi);i=int(np.argmin(hi))
    return i if hi[i]<np.min(np.delete(lo,i)) else None

def main():
    rows=[]
    for seed in (27421,27423,27427):
        rng=np.random.default_rng(seed)
        for d in (2,8,16):
            D=d*2;x=rng.normal(size=D);mean=rng.normal(size=D);scale=np.exp(rng.uniform(-6,3,D))
            for mode in ('raw_diagonal','cross_diagonal','cross_full'):
                m=model(mode,D,rng);prepared=PreparedDirectedScore(m,x,mean,scale)
                p=rng.dirichlet([.25,.25,.25],size=(16,d));p[0,0]*=1-7e-11
                Y=(p@_SIMPLEX).reshape(len(p),D);scores=m.score(x[None],(Y-mean)/scale,source_view='a',target_view='b')[0];winner=int(np.argmin(scores))
                for depth in (0,2,6,12,16):
                    cells=tuple(triangular_envelope(z,np.full(d,depth,dtype=int),engine='vectorized')for z in p)
                    t=time.perf_counter();exact=tuple(prepared.bounds(c)for c in cells);slow_ms=(time.perf_counter()-t)*1000
                    ms=[]
                    for _ in range(5):
                        t=time.perf_counter();fast=fast_bounds(prepared,cells);ms.append((time.perf_counter()-t)*1000)
                    el=np.array([v.lower for v in exact]);eu=np.array([v.upper for v in exact]);fl,fu=np.array(fast.lower),np.array(fast.upper)
                    assert (fl<=el).all()and(eu<=fu).all()and(el<=scores).all()and(scores<=eu).all()
                    sampled=0;worst=0.
                    for rep in range(8):
                        pts=np.stack([np.einsum('fv,fvc->fc',rng.dirichlet([.4,.4,.4],size=d),c.vertices)for c in cells])
                        actual=m.score(x[None],((pts@_SIMPLEX).reshape(len(pts),D)-mean)/scale,source_view='a',target_view='b')[0]
                        assert (fl<=actual).all()and(actual<=fu).all();sampled+=len(actual)
                    a=strict(el,eu);b=strict(fl,fu);c=strict(fast.box_lower,fast.box_upper)
                    assert all(v is None or v==winner for v in (a,b,c))
                    rows.append(dict(seed=seed,facets=d,mode=mode,depth=depth,candidates=len(p),samples=sampled,exact_certified=a is not None,fast_certified=b is not None,box_certified=c is not None,
                        exact_width=float(np.mean(eu-el)),fast_width=float(np.mean(fu-fl)),box_width=float(np.mean(np.asarray(fast.box_upper)-fast.box_lower)),
                        exact_ms=slow_ms,fast_ms=statistics.median(ms),logical_bits=sum(fast.logical_bits)))
    print(json.dumps({'rows':rows},indent=2))
if __name__=='__main__':main()

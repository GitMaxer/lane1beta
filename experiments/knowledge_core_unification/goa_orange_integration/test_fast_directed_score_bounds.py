import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .test_directed_score_bounds import model
from .directed_score_bounds import PreparedDirectedScore
from .triangular_facet_geometry import triangular_envelope
from .fast_directed_score_bounds import fast_bounds

def test_fast_outward_encloses_exact_triangles_and_actual_samples():
    rng=np.random.default_rng(27411)
    for mode in ('raw_diagonal','cross_diagonal','cross_full'):
        for d in (1,3,8):
            D=d*2;m=model(mode,D,rng);mean=rng.normal(size=D);scale=np.exp(rng.uniform(-6,3,D));x=rng.normal(size=D)
            prepared=PreparedDirectedScore(m,x,mean,scale)
            for depth in (0,1,6,16):
                p=rng.dirichlet([.15,.15,.15],size=(8,d));p[0,0]*=1-7e-11
                cells=tuple(triangular_envelope(z,np.full(d,depth,dtype=int))for z in p)
                fast=fast_bounds(prepared,cells)
                direct=m.score(x[None],((p@_SIMPLEX).reshape(len(p),D)-mean)/scale,source_view='a',target_view='b')[0]
                for i,c in enumerate(cells):
                    slow=prepared.bounds(c)
                    assert fast.box_lower[i]<=fast.lower[i]<=slow.lower<=direct[i]<=slow.upper<=fast.upper[i]<=fast.box_upper[i]

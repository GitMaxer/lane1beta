from fractions import Fraction as F
import numpy as np
import pytest
from ..goa_orange.cross_space import _SIMPLEX
from .contrastive_orientation import ContrastiveOrientation
from .triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from .directed_score_bounds import PreparedDirectedScore,triangle_extrema,box_extrema

def test_exact_triangle_edge_interior_and_degenerate():
    v=((F(0),F(0)),(F(1),F(0)),(F(0),F(1)))
    assert triangle_extrema(v,(F(1),F(1)),(F(-1),F(-1)))==(F(-1,2),F(0))
    assert triangle_extrema(v,(F(1),F(1)),(F(-2),F(-2)))==(F(-3,2),F(0))
    assert triangle_extrema(v,(F(0),F(0)),(F(1),F(-1)))==(F(-1),F(1))
    assert box_extrema(v,(F(1),F(1)),(F(-2),F(-2)))[0]==F(-2)

def model(mode,D,rng):
    if mode=='raw_diagonal':w=rng.uniform(0,4,D)
    elif mode=='cross_diagonal':w=np.r_[rng.normal(size=D),rng.uniform(0,4,D)]
    else:w=np.r_[rng.normal(size=D*D),rng.uniform(0,4,D)]
    return ContrastiveOrientation(mode,'a','b',D,tuple(map(float,w)),.01,1,True)

def test_actual_numeric_scores_inside_full_and_compact_cells():
    rng=np.random.default_rng(27401)
    for mode in ('raw_diagonal','cross_diagonal','cross_full'):
        for d in (1,3,8):
            D=d*2;m=model(mode,D,rng);mean=rng.normal(size=D);scale=np.exp(rng.uniform(-3,1,D));x=rng.normal(size=D)
            prepared=PreparedDirectedScore(m,x,mean,scale)
            for depth in (0,1,4,12,16):
                p=rng.dirichlet([.2,.2,.2],size=d)
                if depth!=0:p[0]*=1-5e-11
                cell=triangular_envelope(p,np.full(d,depth,dtype=int));bd=prepared.bounds(cell)
                Y=((p@_SIMPLEX).ravel()-mean)/scale;score=float(m.score(x[None],Y[None],source_view='a',target_view='b')[0,0])
                assert bd.box_lower<=bd.lower<=score<=bd.upper<=bd.box_upper
                # Several genuinely interior points generated from same cell.
                for _ in range(4):
                    weights=rng.dirichlet([1,1,1],size=d);z=np.einsum('fv,fvc->fc',weights,cell.vertices)
                    Y=((z@_SIMPLEX).ravel()-mean)/scale;score=float(m.score(x[None],Y[None],source_view='a',target_view='b')[0,0])
                    assert bd.lower<=score<=bd.upper

def test_zero_target_penalty_directed_model_and_input_guard():
    m=ContrastiveOrientation('cross_full','a','b',2,(1.,-.7,.4,1.,0.,0.),.01,1,True)
    p=PreparedDirectedScore(m,np.array([1.,-.3]),[0.,0.],[1.,1.])
    b=p.bounds(TriangleEnvelope((0,),(0,)))
    assert b.lower<0<b.upper and b.box_lower<=b.lower
    with pytest.raises(ValueError):PreparedDirectedScore(m,[1.,0.],[0.,0.],[1.,0.])

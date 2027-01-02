import struct
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .triangular_facet_geometry import TriangleEnvelope
from .contrastive_orientation import ContrastiveOrientation
from .directed_score_bounds import PreparedDirectedScore
from .candidate_set_calibration import RankedObservation,fit_candidate_set,apply_candidate_set
from .progressive_interval_set import progressive_calibrated_read
from .counterfactual_set_priority import hypothetical_children

def test_child_code_and_unchanged_other_facet():
    p=TriangleEnvelope((2,3),(5,30),engine='vectorized')
    children=hypothetical_children(p,1)
    assert len(children)==4
    for i,c in enumerate(children):
        assert c.depths==(2,4) and c.codes==(5,120+i)
        assert np.array_equal(c.vertices[0],p.vertices[0])

def test_source_blind_first_choice_and_exact_numeric_enclosure():
    rng=np.random.default_rng(27809);m=ContrastiveOrientation('raw_diagonal','a','b',4,(1.,1.,1.,1.),.01,1,True);P=PreparedDirectedScore(m,[0.]*4,[0.]*4,[1.]*4);c=('a','b','c','d')
    cal=fit_candidate_set(tuple(RankedObservation(str(i),c,(1.,0.,2.,3.),'a')for i in range(9)))
    arr=(rng.dirichlet([1,1,1],size=(4,2)),rng.dirichlet([1,1,1],size=(4,2)))
    outputs=[]
    for points in arr:
        kw=dict(candidates=c,points=points,budget_bits=64,round_width=2,max_depth=8,lookahead_candidates=4)
        v=progressive_calibrated_read(P,cal,**kw);outputs.append(v)
        score=tuple(m.score(np.zeros((1,4)),(points@_SIMPLEX).reshape(4,4),source_view='a',target_view='b')[0])
        exact=apply_candidate_set(cal,candidates=c,distances=score).candidates
        assert set(v.guaranteed_numeric_inclusion)<=set(exact)<=set(v.possible) and v.logical_bits<=64 and v.lookahead_evaluations>0
    def slots(v):
        n=struct.unpack_from('!H',v.round_wire)[0]
        return tuple(z>>2 for z in struct.unpack_from('!'+'H'*n,v.round_wire,2))
    assert slots(outputs[0])==slots(outputs[1])

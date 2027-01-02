import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .contrastive_orientation import ContrastiveOrientation
from .directed_score_bounds import PreparedDirectedScore
from .triangular_facet_geometry import triangular_envelope
from .candidate_set_calibration import RankedObservation,fit_candidate_set,apply_candidate_set
from .missing_calibrated_witness import missing_set_witness

def test_missing_facet_constructive_membership_change_over_known_cell():
    m=ContrastiveOrientation('raw_diagonal','a','b',2,(1.,1.),.01,1,True);prepared=PreparedDirectedScore(m,[0.,0.],[0.,0.],[1.,1.])
    c=('missing','known');cal=fit_candidate_set(tuple(RankedObservation(str(i),c,(0.,1.),'missing')for i in range(9)))
    p=np.array([[[np.nan]*3],[[.8,.1,.1]]]);cells=tuple(triangular_envelope(z,np.array([0 if i==0 else 10]))for i,z in enumerate(p))
    w=missing_set_witness(prepared,cal,candidates=c,cells=cells,known=((False,),(True,)))
    assert w and w.candidate=='missing' and 'missing'in w.low_guaranteed and 'missing'not in w.high_possible and not w.factual_match_verified
    rng=np.random.default_rng(27871)
    for _ in range(12):
        known=rng.dirichlet([1,1,1])@cells[1].vertices[0]
        for completion,want in ((w.low_completion,True),(w.high_completion,False)):
            candidate,facet,weights=completion[0];bary=np.array([a/b for a,b in weights]);scores=m.score(np.zeros((1,2)),np.stack((bary,known))@_SIMPLEX,source_view='a',target_view='b')[0]
            s=apply_candidate_set(cal,candidates=c,distances=tuple(scores))
            assert ('missing'in s.candidates)==want
def test_observed_only_and_insufficient_groups_no_witness():
    m=ContrastiveOrientation('raw_diagonal','a','b',2,(1.,1.),.01,1,True);P=PreparedDirectedScore(m,[0.,0.],[0.,0.],[1.,1.]);c=('a','b')
    cal=fit_candidate_set(tuple(RankedObservation(str(i),c,(0.,1.),'a')for i in range(4)))
    cell=triangular_envelope(np.array([[np.nan]*3]),np.array([0]))
    assert missing_set_witness(P,cal,candidates=c,cells=(cell,cell),known=((False,),(False,))) is None

def test_progressive_optional_guard_stops_only_on_constructive_proof():
    from .progressive_interval_set import progressive_calibrated_read
    m=ContrastiveOrientation('raw_diagonal','a','b',2,(1.,1.),.01,1,True);P=PreparedDirectedScore(m,[0.,0.],[0.,0.],[1.,1.]);c=('missing','known')
    cal=fit_candidate_set(tuple(RankedObservation(str(i),c,(0.,1.),'missing')for i in range(9)))
    p=np.array([[[np.nan]*3],[[.8,.1,.1]]])
    a=progressive_calibrated_read(P,cal,candidates=c,points=p,budget_bits=64,max_depth=16)
    b=progressive_calibrated_read(P,cal,candidates=c,points=p,budget_bits=64,max_depth=16,ambiguity_check_interval=1)
    assert a.ambiguity_witness is None and a.ambiguity_checks==0
    assert b.status=='irreducible_numeric_set_ambiguity' and b.ambiguity_witness and not b.exact_numeric_set
    assert b.logical_bits<a.logical_bits and b.depths[0]==(0,)
    actual=np.array([[[.333,.333,.334]],[[.8,.1,.1]]])
    x=progressive_calibrated_read(P,cal,candidates=c,points=actual,budget_bits=64)
    y=progressive_calibrated_read(P,cal,candidates=c,points=actual,budget_bits=64,ambiguity_check_interval=1)
    assert x==y and y.ambiguity_checks==0

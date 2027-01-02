from dataclasses import replace
import numpy as np
import pytest
from .contrastive_orientation import ContrastiveOrientation
from .directed_score_bounds import PreparedDirectedScore
from .triangular_facet_geometry import triangular_envelope
from .candidate_set_calibration import RankedObservation,fit_candidate_set
from .missing_calibrated_witness import missing_set_witness
from .missing_witness_memo import MissingWitnessMemo
from .progressive_interval_set import progressive_calibrated_read

def test_exact_cache_reuse_matches_full_witness_and_stays_bounded():
    m=ContrastiveOrientation('raw_diagonal','a','b',4,(1.,1.,1.,1.),.01,1,True);p=PreparedDirectedScore(m,[0.]*4,[0.]*4,[1.]*4)
    c=('missing','known','other')
    cal=fit_candidate_set(tuple(RankedObservation(str(i),c,(0.,1.,2.),'missing')for i in range(9)))
    values=np.array([[[np.nan]*3,[np.nan]*3],[[.8,.1,.1],[.8,.1,.1]],[[.95,.025,.025],[.95,.025,.025]]]);known=((False,False),(True,True),(True,True))
    memo=MissingWitnessMemo(p)
    for k in (0,2,4,8,12,16):
        cells=tuple(triangular_envelope(z,np.full(2,0 if i==0 else k,dtype=int))for i,z in enumerate(values))
        a=missing_set_witness(p,cal,candidates=c,cells=cells,known=known)
        b=missing_set_witness(p,cal,candidates=c,cells=cells,known=known,memo=memo)
        assert a==b
        assert memo.retained_cells<=len(c)
    assert memo.extrema_calls==2 and memo.bound_calls<6*len(c)
    with pytest.raises(ValueError):memo.begin(PreparedDirectedScore(m,[0.]*4,[0.]*4,[1.]*4),cells)
    p.x=tuple([p.x[0]+1,*p.x[1:]])
    with pytest.raises(ValueError):memo.begin(p,cells)

def test_progressive_cache_matches_exact_schedule_and_witness():
    m=ContrastiveOrientation('raw_diagonal','a','b',2,(1.,1.),.01,1,True);p=PreparedDirectedScore(m,[0.,0.],[0.,0.],[1.,1.]);c=('missing','known')
    cal=fit_candidate_set(tuple(RankedObservation(str(i),c,(0.,1.),'missing')for i in range(9)))
    points=np.array([[[np.nan]*3],[[.8,.1,.1]]]);kw=dict(candidates=c,points=points,budget_bits=64,ambiguity_check_interval=1)
    a=progressive_calibrated_read(p,cal,**kw);b=progressive_calibrated_read(p,cal,**kw,ambiguity_cache=True)
    assert a==replace(b,ambiguity_bounds_cached=0,ambiguity_extrema_cached=0) and b.ambiguity_witness
    assert b.ambiguity_bounds_cached<=len(c)*b.ambiguity_checks and b.ambiguity_extrema_cached==1

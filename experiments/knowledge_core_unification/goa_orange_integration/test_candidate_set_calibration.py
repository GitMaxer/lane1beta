import pytest
from .candidate_set_calibration import RankedObservation,fit_candidate_set,apply_candidate_set

def test_group_max_and_ties_not_sample_count():
    c=('a','b','c','d');r=RankedObservation('same',c,(0.,1.,1.,2.),'b')
    denied=fit_candidate_set((r,)*100)
    assert denied.threshold is None and denied.order_rank==2
    assert apply_candidate_set(denied,candidates=c,distances=r.distances).candidates==c
    rows=tuple(RankedObservation(str(i),c,r.distances,'a'if i else 'b')for i in range(9))
    k=fit_candidate_set(rows)
    assert len(k.groups)==9 and k.threshold==3
    assert apply_candidate_set(k,candidates=c,distances=r.distances).candidates==c[:3]
    assert apply_candidate_set(k,candidates=c,distances=(0.,1.,2.,2.)).candidates==c

def test_margin_uses_only_declared_scores():
    c=('a','b','c');rows=tuple(RankedObservation(str(i),c,(1.,2.,4.),'b')for i in range(9))
    for mode in ('gap','normalized_gap'):
        k=fit_candidate_set(rows,mode=mode)
        assert apply_candidate_set(k,candidates=c,distances=(4.,5.,8.)).candidates==('a','b')
        with pytest.raises(ValueError):apply_candidate_set(k,candidates=('a','a'),distances=(1.,2.))
        assert not k.execution_permitted and not k.exchangeability_verified

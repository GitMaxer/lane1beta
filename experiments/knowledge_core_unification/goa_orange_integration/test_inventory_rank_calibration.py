from .candidate_set_calibration import RankedObservation
from .inventory_rank_calibration import fit_inventory_rank,apply_inventory_rank,deterministic_subsets
import pytest

def test_exact_ties_fraction_and_inventory_guard():
    rows=tuple(RankedObservation(str(i),('a','b','c','d'),(0.,0.,1.,2.),'a')for i in range(9))
    cal=fit_inventory_rank(rows)
    assert cal.threshold==(1,2) and len(cal.group_scores)==9
    same=apply_inventory_rank(cal,candidates=rows[0].candidates,distances=rows[0].distances)
    assert same.candidates==('a','b') and not same.execution_permitted
    q=dict(candidates=('a','b','c','d','e','f'),distances=(0.,0.,1.,2.,3.,4.))
    guarded=apply_inventory_rank(cal,**q)
    assert guarded.candidates==q['candidates'] and guarded.status=='unqualified_inventory_full_set' and not guarded.size_observed
    exploratory=apply_inventory_rank(cal,**q,guard=False)
    assert exploratory.candidates==('a','b','c') and exploratory.status=='exploratory_out_of_size_numeric_only'
    with pytest.raises(ValueError):apply_inventory_rank(cal,candidates=('a','b'),distances=(0.,float('nan')))

def test_subsets_keep_observed_and_group_max_not_as_independent_votes():
    rows=tuple(RankedObservation(str(i),tuple(map(str,range(12))),tuple(map(float,range(12))),'2')for i in range(4))
    sub=deterministic_subsets(rows)
    assert len(sub)==20 and all(r.observed in r.candidates for r in sub)
    cal=fit_inventory_rank(sub)
    assert len(cal.group_scores)==4 and cal.threshold is None and cal.observed_sizes==(4,6,8,10,12)
    z=apply_inventory_rank(cal,candidates=sub[0].candidates,distances=sub[0].distances)
    assert z.status=='insufficient_groups_full_set'

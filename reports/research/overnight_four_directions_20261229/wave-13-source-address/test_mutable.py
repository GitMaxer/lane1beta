import pytest
from mutable_index import MutableMIH
from packed import flat_knn
def test_atomic_preflight_stale_and_conflicting():
    x=MutableMIH({1:0,2:4});e=x.epoch
    with pytest.raises(ValueError):x.edit(1,-1,e)
    assert x.codes=={1:0,2:4} and x.epoch==e
    assert x.edit(1,0,e)==e
    x.edit(1,7,e)
    with pytest.raises(ValueError):x.edit(2,None,e)
    with pytest.raises(ValueError):x.radius(0,8,expected_epoch=e)
    assert x.radius(0,8,expected_epoch=x.epoch)['ranked']==flat_knn(x.codes,0)
def test_missing_posting_fails_before_mutation():
    x=MutableMIH({1:0});x.tables[0][0].remove(1)
    old=x.epoch
    with pytest.raises(ValueError):x.edit(1,2,old)
    assert x.epoch==old and x.codes=={1:0}
def test_remove_clears_all_postings():
    x=MutableMIH({1:0,2:0})
    x.edit(1,None,0)
    assert all(1 not in v for t in x.tables for v in t.values())
    assert x.radius(0,0)['ranked']==[(0,2)]

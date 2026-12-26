import pytest
import torch
from ziwago.core.plasticity_diagnostics import compare_plasticity_thresholds


@pytest.mark.parametrize("threshold,lost,added", [(3.,0,0),(4.,1,0),(2.,0,1)])
def test_selection(threshold,lost,added):
    w = torch.tensor([-1.,2.,-3.,4.,100.])
    m = torch.tensor([True,True,True,True,False])
    before = w.clone()
    r = compare_plasticity_thresholds(w,m,3.,threshold)
    assert r["reference_count"] == 2
    assert r["lost_count"] == lost
    assert r["added_count"] == added
    assert r["masks_match"] == (lost == added == 0)
    assert not r["release_permitted"]
    assert torch.equal(w,before)


def test_weight_loss():
    w = torch.tensor([1.,3.,4.])
    r = compare_plasticity_thresholds(w,torch.ones_like(w,dtype=torch.bool),3.,4.)
    assert r["jaccard"] == .5
    assert r["lost_weight_fraction"] == 3/7


def test_empty():
    r = compare_plasticity_thresholds(torch.ones(2),torch.zeros(2,dtype=torch.bool),1.,2.)
    assert r["jaccard"] == 1
    assert r["recall"] is None


@pytest.mark.parametrize("threshold", [-1.,float("nan"),float("inf")])
def test_invalid(threshold):
    with pytest.raises(ValueError):
        compare_plasticity_thresholds(torch.ones(2),torch.ones(2,dtype=torch.bool),1.,threshold)


def test_overflowed_weight_mass_is_not_reported_as_evidence():
    values = torch.full((3,),1e308,dtype=torch.float64)
    with pytest.raises(ValueError, match="mass overflow"):
        compare_plasticity_thresholds(values,torch.ones_like(values,dtype=torch.bool),0.,1.)

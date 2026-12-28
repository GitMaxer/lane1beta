"""Public nonnegative integer count aggregate must not wrap int64."""
from copy import deepcopy
import pytest
import torch

from ziwago.core.criticality import CriticalityMonitor

def t(values,dtype=torch.int64):
    return torch.tensor(values,dtype=dtype)

@pytest.mark.parametrize("values",[
    [2**62,2**62],                  # negative wrapped sum
    [2**62]*4,                     # zero wrapped sum
    [2**62]*4+[7],                 # positive wrapped sum
    [2**63-1,2**63-1],             # negative -2 wrap
    [2**63-1,0],                   # exact int64 upper bound
    [2**62,1],                     # conservative risk bound, exact sum legal
])
def test_integral_activity_sum_matches_exact_python_integer(values):
    m=CriticalityMonitor()
    sp=t(values);z=t([0])
    assert m._validated_activity_total(sp,"spikes")==float(sum(values))
    m.push(sp,z)
    assert list(m.activity)==[float(sum(values))]
    m.push_zones({"A":sp})
    assert list(m.zone_activity["A"])==[float(sum(values))]

def test_noncontiguous_extreme_and_negative_underflow_rejection_atomic():
    m=CriticalityMonitor()
    sp=t([[2**62,1],[2**62,1],[2**62,1],[2**62,1]])[:,0]
    assert not sp.is_contiguous()
    m.push(sp,t([0]))
    assert list(m.activity)==[float(2**64)]
    before=deepcopy(vars(m))
    # Negative input remains rejected even if signed aggregate might wrap.
    bad=t([-(2**63),-(2**63),0])
    with pytest.raises(ValueError,match="non-negative"):
        m.push(bad,t([0]))
    assert vars(m)==before
    with pytest.raises(ValueError,match="non-negative"):
        m.push_zones({"good":sp,"bad":bad})
    assert vars(m)==before
    with pytest.raises(ValueError,match="non-negative"):
        m.push(sp,bad)
    assert vars(m)==before

@pytest.mark.parametrize("dtype",[torch.bool,torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64])
def test_usual_integral_inputs_keep_exact_existing_sum(dtype):
    m=CriticalityMonitor()
    x=t([0,1,1,0,1],dtype)
    assert m._validated_activity_total(x,"spikes")==float(x.sum().item())
    assert m._validated_activity_total(x[:0],"empty")==0.0

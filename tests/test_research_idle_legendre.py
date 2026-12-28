import pytest
import torch
from ziwago.research.idle_legendre import IdleLegendre

def test_gap_grouping_matches_float64_reference():
    m=IdleLegendre(3,144.,max_idle=255)
    x=torch.tensor([1.,2.,3.]);v=m.step(x).clone()
    for _ in range(135):v=m.a@v
    m.idle(135)
    assert torch.allclose(m.state,v,atol=1e-13,rtol=1e-12)
    assert m.report()["logical_ticks"]==136
    assert m.report()["executed_state_transitions"]==5

def test_bounded_input_validation():
    m=IdleLegendre(2,72.,max_idle=12)
    for k in (-1,13,1.5,True):
        with pytest.raises(ValueError):m.idle(k)
    with pytest.raises(ValueError):m.step(torch.tensor([0.,float("nan")]))

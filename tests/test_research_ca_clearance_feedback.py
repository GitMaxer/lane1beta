import pytest
from ziwago.research.ca_clearance_feedback import CalciumClearanceFeedback
def test_causal_limit_atp_and_withdrawal():
    c=CalciumClearanceFeedback()
    assert c.command==1.
    for _ in range(500):c.observe(10.,1.,True)
    assert 3.99<c.command<=4
    assert c.observe(10.,.96,True)==1
    assert c.observe(10.,1.,True)>1
    assert c.observe(10.,1.,False)==1
def test_invalid_observed_state():
    c=CalciumClearanceFeedback()
    with pytest.raises(ValueError):c.observe(float("nan"),1.,True)
    with pytest.raises(ValueError):c.observe(1.,1.1,True)

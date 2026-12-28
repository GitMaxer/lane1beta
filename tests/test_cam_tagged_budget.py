import math
import pytest
from ziwago.research.cam_tagged_budget import TaggedBudget,atp_forecast,tagged_admission_if_scoped,finish_tagged_if_scoped

def test_forecast_equilibrium_and_monotonicity():
    assert atp_forecast(.8,.625,500,.0005,.0002)==pytest.approx(.8)
    assert atp_forecast(.9,.5,1000,.0005,.0002)>atp_forecast(.9,1.5,1000,.0005,.0002)
    assert atp_forecast(.9,.625,0,.0005,.0002)==pytest.approx(.9)
    with pytest.raises(ValueError):atp_forecast(.9,float('nan'),100,.0005,.0002)

def test_budget_bounds_and_default_off_no_owner_access():
    for kwargs in ({"max_events":0},{"max_events":True},{"stress_ticks":65},{"reserve":float('inf')},{"stress_load":.5}):
        with pytest.raises(ValueError):TaggedBudget(**kwargs)
    assert tagged_admission_if_scoped(object(),object(),False) is False
    finish_tagged_if_scoped(object(),object(),None)

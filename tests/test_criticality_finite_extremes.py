"""Public finite-derived arithmetic contracts: independent extreme controls."""
from copy import deepcopy
from decimal import Decimal, localcontext
import math

import numpy as np
import pytest
import torch

from ziwago.core.criticality import CriticalityMonitor

def t(x):
    return torch.tensor([x], dtype=torch.float64)

def test_cumulative_avalanche_overflow_rejects_before_any_state_change():
    m = CriticalityMonitor(k_max=4, window_size=12)
    z = t(0.0); x = t(1e308)
    m.push(x,z)
    before = deepcopy(vars(m))
    with pytest.raises(ValueError,match="accumulated avalanche size must be finite"):
        m.push(x,z)
    assert vars(m)==before
    with pytest.raises(ValueError,match="finite"):
        m.push(t(1.0),t(float("nan")))
    assert vars(m)==before
    m.push(z,z)
    assert list(m.aval_sizes)==[1e308] and list(m.aval_durs)==[1]
    # The correction retry must equal a receiver that never saw the rejection.
    c=CriticalityMonitor(k_max=4,window_size=12);c.push(x,z);c.push(z,z)
    assert vars(m)==vars(c)

def test_closed_avalance_mean_is_representable_even_if_sum_overflows():
    m=CriticalityMonitor();z=t(0.0)
    for x in (1e308,1.5e308):
        m.push(t(x),z);m.push(z,z)
    with localcontext() as ctx:
        ctx.prec=80
        expected=float(sum(Decimal.from_float(x) for x in (1e308,1.5e308))/2)
    assert math.isfinite(m.stats()["aval_mean_size"])
    assert m.stats()["aval_mean_size"]==pytest.approx(expected,rel=2e-16)

def test_extreme_zone_mean_resize_and_mixed_bad_batch_atomic():
    m=CriticalityMonitor(k_max=4,window_size=12)
    for v in (1e308,1.7e308):
        m.push_zones({"A":t(v),"B":t(0.0)})
    with localcontext() as ctx:
        ctx.prec=80
        expected=float((Decimal.from_float(1e308)+Decimal.from_float(1.7e308))/2)
    assert m.zone_activity_mean["A"]==pytest.approx(expected,rel=2e-16)
    before=deepcopy(vars(m))
    with pytest.raises(ValueError,match="finite"):
        m.push_zones({"A":t(1e308),"B":t(float("inf"))})
    assert vars(m)==before
    m.configure_window(8)
    assert m.zone_activity_mean["A"]==pytest.approx(expected,rel=2e-16)
    assert m.zone_activity_mean["B"]==0.0

@pytest.mark.parametrize("x",([1e-300,2e-300,1e300,2e300],
                              [1e-200,1.5e-200,1e200,1.5e200]))
def test_dynamic_range_ratio_overflow_finite_log_oracle(x):
    r=[0.0,.2,.8,1.0]
    lo=float(np.interp(.1,r,x));hi=float(np.interp(.9,r,x))
    assert math.isinf(hi/lo) and lo>0 and math.isfinite(hi)
    with localcontext() as ctx:
        ctx.prec=80
        expected=float((Decimal.from_float(hi).log10()-Decimal.from_float(lo).log10())*10)
    assert CriticalityMonitor().dynamic_range(r,x)==pytest.approx(expected,rel=2e-16)

def test_underflow_to_zero_remains_explicitly_undefined():
    with pytest.raises(ValueError,match="I10 or I90 is zero"):
        CriticalityMonitor().dynamic_range([0,.9,.95,1],[0.,5e-324,1e-323,1.5e-323])

def test_finite_ordinary_reference_sum_and_ratio_preserved():
    m=CriticalityMonitor(k_max=4,window_size=12)
    z=t(0.0)
    for v in (0.,2.,3.,0.,4.,5.,0.,0.):
        m.push(t(v),z)
        m.push_zones({"A":t(v),"B":t(v/3)})
        for k,q in m.zone_activity.items():
            assert m.zone_activity_mean[k] == sum(q)/len(q)
    assert list(m.aval_sizes)==[5.,9.]
    assert m.stats()["aval_mean_size"]==sum(m.aval_sizes)/len(m.aval_sizes)
    for r,x in (([0,.1,.5,.9,1],[0,1,5,9,10]),([0,.2,.8,1],[5e-324,1e-323,1.5e-323,2e-323])):
        lo=float(np.interp(.1,r,x));hi=float(np.interp(.9,r,x))
        assert lo>0 and hi>0 and math.isfinite(hi/lo)
        assert m.dynamic_range(r,x)==float(10*np.log10(hi/lo))

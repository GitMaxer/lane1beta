import math
import pytest
from tools.probes.action_bridge_envelope import conditional_crossing_envelope


def test_constant_drift_no_leak_recovers_exact_bridge_law():
    result=conditional_crossing_envelope(start=.7,end=.8,threshold=1.,duration_s=.2,sigma=.5,leak_rate=0.,drift_max=3.,gpi_rate=0.)
    expected=math.exp(-2*.3*.2/(.5**2*.2))
    assert result.lower==result.upper==result.secant
    assert result.secant==pytest.approx(expected)


def test_observed_crossing_not_hidden():
    result=conditional_crossing_envelope(start=.02,end=.041,threshold=.04,duration_s=.001,sigma=.02,leak_rate=2.,drift_max=5.,gpi_rate=100.)
    assert result.lower==result.upper==1.


def test_native_scale_conservative_order_and_shorter_window():
    kw=dict(start=.0398,end=.0398,threshold=.04,sigma=.02,leak_rate=2.,drift_max=5.,gpi_rate=100.)
    short=conditional_crossing_envelope(duration_s=.001,**kw)
    long=conditional_crossing_envelope(duration_s=.004,**kw)
    assert 0<short.lower<short.secant<short.upper<1
    assert short.barrier_error<long.barrier_error
    assert long.upper==1.


@pytest.mark.parametrize('bad',[dict(sigma=0.),dict(duration_s=float('nan')),dict(leak_rate=-1.),dict(leak_rate=1e6)])
def test_no_unjustified_certificate(bad):
    params=dict(start=.0398,end=.0398,threshold=.04,duration_s=.001,sigma=.02,leak_rate=2.,drift_max=5.,gpi_rate=100.)
    params.update(bad)
    with pytest.raises(ValueError):conditional_crossing_envelope(**params)

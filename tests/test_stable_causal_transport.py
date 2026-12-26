import pytest
import torch

from ziwago.core.multirate import MinicolumnStateHierarchy


@pytest.mark.parametrize("tau", [10., 20., 20.000001, 19.999999, 60.])
@pytest.mark.parametrize("dt", [1e-8, 1., 40., 1000.])
def test_transport_matrix_exponential(tau, dt):
    model = MinicolumnStateHierarchy(1, tau_m=20., tau_ampa=tau)
    # Independent linear system for voltage relative to resting potential.
    matrix = torch.tensor([[-1/20., 1/20.], [0., -1/tau]], dtype=torch.float64)
    initial = torch.tensor([0., 1.], dtype=torch.float64)
    expected = torch.matrix_exp(matrix * dt) @ initial
    zero = torch.zeros(1, dtype=torch.float64)
    voltage, ampa, *_ = model.exact_lazy_propagate(
        zero + model.e_l, zero + 1, zero, zero, zero, dt)
    assert float(voltage - model.e_l) == pytest.approx(float(expected[0]), abs=2e-12, rel=1e-9)
    assert float(ampa) == pytest.approx(float(expected[1]), abs=2e-12, rel=1e-9)


def test_transport_semigroup():
    model = MinicolumnStateHierarchy(2, tau_ampa=20.000001)
    initial = tuple(torch.tensor([a, b], dtype=torch.float64)
                    for a, b in [(-65., -70.), (1., 2.), (.2, .3), (.1, .4), (.5, .8)])
    direct = model.exact_lazy_propagate(*initial, 37.)
    split = model.exact_lazy_propagate(*model.exact_lazy_propagate(*initial, 12.), 25.)
    for a, b in zip(direct, split):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)

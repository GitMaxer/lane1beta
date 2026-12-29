"""Actual MoE modulation admission with already-scored physical credit."""
from decimal import Decimal
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pytest
import torch

from test_wave36_prediction_provenance import fixture
from test_wave35_historical_dendritic_credit import owner, context
from ziwago.cortex.column import CorticalColumn
from ziwago.cortex.moe_cortex import export_runtime_tree, verify_runtime_tensor_versions
from ziwago.cortex.spiking_language import _PREDICTIONS
from ziwago.organism.trainer_handoff import data_sha256


class FloatOnly:
    def __float__(self):
        return 0.1


class FailingFloat(float):
    def __mul__(self, _):
        raise TypeError("not a native scalar multiplication")


def digest(value):
    return data_sha256(value.export_state_dict())


def live_versions(value):
    versions = {}
    snapshot = value.export_state_dict(reuse_tensors=True, versions=versions)
    return data_sha256(snapshot), versions


@pytest.mark.parametrize("bad", ["0.1", Decimal("0.1"), FloatOnly(), FailingFloat(.1)],
                         ids=["str", "decimal", "float-only", "float-subclass"])
@pytest.mark.parametrize("external", [False, True])
def test_bad_f_mod_rejected_before_native_owner_or_credit_changes(bad, external):
    m, out, loop = fixture(compact=True)
    before, versions = live_versions(m)
    loop_before = digest(loop)
    prediction = _PREDICTIONS[loop]
    rng = torch.get_rng_state().clone()
    tick = m.global_clock_tick
    kwargs = {"organism_context": context(tick + 1)} if external else {}
    with pytest.raises(ValueError, match="cortical f_mod"):
        m.step(torch.ones(8), route_lock_ids=[0, 1], f_mod=bad, learn=False, **kwargs)
    after, after_versions = live_versions(m)
    assert m.global_clock_tick == tick and after == before
    verify_runtime_tensor_versions(versions)
    assert after_versions.keys() == versions.keys()
    assert digest(loop) == loop_before
    assert _PREDICTIONS[loop] is prediction and not getattr(out, "_credit_used", False)
    assert torch.equal(torch.get_rng_state(), rng)
    # Rejection leaves the actual previous physical credit usable.
    assert loop.learn(out, 102, loop.token_ids)["updated"]


def forward(m, f_mod, *, external=False, override=None):
    ctx = context(m.global_clock_tick + 1) if external else None
    if override is not None:
        ctx["f_mod"] = override
    return m.step(torch.ones(8), route_lock_ids=[0, 1], learn=False,
                  f_mod=f_mod, organism_context=ctx)


@pytest.mark.parametrize("value", [1, True, 0, False, -1, .123456789, Fraction(1, 3)])
def test_supported_python_numeric_unchanged(value):
    a, b = owner(), owner()
    torch.manual_seed(321)
    x = forward(a, value)
    torch.manual_seed(321)
    y = forward(b, float(value))
    assert data_sha256(export_runtime_tree(x)) == data_sha256(export_runtime_tree(y))
    assert digest(a) == digest(b)


@pytest.mark.parametrize("value", [np.float16(.12345), np.float32(.123456789),
    np.float64(.123456789), np.longdouble(.123456789), np.int32(2), np.bool_(True),
    torch.tensor(.123456789), torch.tensor(.12345, dtype=torch.float16)])
def test_numpy_and_ordinary_tensor_gain_keeps_legacy_product(value):
    m = owner()
    original = CorticalColumn.step
    seen = []
    def observe(col, *args, **kwargs):
        seen.append((next(i for i, c in enumerate(m.columns) if c is col),
                     kwargs["f_mod"]))
        return original(col, *args, **kwargs)
    with patch.object(CorticalColumn, "step", observe):
        result = forward(m, value)
    assert len(seen) == 2
    gates = result.gating_weights.detach().cpu().tolist()
    assert all(0.0 < gates[i] < 1.0 for i, _ in seen)
    for i, actual in seen:
        expected = value * gates[i]
        assert type(actual) is type(expected)
        if torch.is_tensor(expected):
            assert actual.dtype == expected.dtype and torch.equal(actual, expected)
        else:
            assert actual.dtype == expected.dtype
            # longdouble may contain non-value padding bytes on some ABIs.
            if expected.dtype == np.dtype(np.longdouble):
                assert actual == expected and np.signbit(actual) == np.signbit(expected)
            else:
                assert actual.tobytes() == expected.tobytes()


def test_external_context_authoritative_override_keeps_legacy_precedence():
    a, b = owner(), owner()
    torch.manual_seed(321)
    x = forward(a, "ignored raw argument", external=True, override=.4)
    torch.manual_seed(321)
    y = forward(b, .4, external=True, override=.4)
    assert data_sha256(export_runtime_tree(x)) == data_sha256(export_runtime_tree(y))
    assert digest(a) == digest(b)

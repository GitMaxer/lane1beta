"""Reject malformed effective plasticity controls before native credit use."""
import pytest
import torch

from test_wave36_prediction_provenance import fixture
from test_wave35_historical_dendritic_credit import sha
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import _PREDICTIONS


@pytest.mark.parametrize("mod,chemistry", [
    (1., {"da": "bad"}),
    (1., {"da": float("inf")}),
    (1., {"da_phasic": None}),
    (1., {"da_phasic": float("nan")}),
    (1., {"ach": float("nan")}),
    (float("nan"), {}),
    (float("inf"), {}),
])
def test_bad_native_control_retains_receipt_and_all_owners_then_can_retry(mod, chemistry):
    m, out, loop = fixture()
    before = sha(m)
    loop_before = data_sha256(loop.export_state_dict())
    receipt = _PREDICTIONS[loop]
    with pytest.raises(ValueError, match="must be finite"):
        loop.learn(out, 102, loop.token_ids, task_modulation=mod, modulators=chemistry)
    assert sha(m) == before
    assert data_sha256(loop.export_state_dict()) == loop_before
    assert _PREDICTIONS[loop] is receipt and not getattr(out, "_credit_used", False)
    report = loop.learn(out, 102, loop.token_ids, task_modulation=.8,
                        modulators={"da": .4, "ach": .6})
    assert report["updated"] and loop not in _PREDICTIONS


def test_bad_physical_batch_chemistry_precedes_vocabulary_growth():
    m, out, loop = fixture()
    before = sha(m)
    loop_before = data_sha256(loop.export_state_dict())
    receipt = _PREDICTIONS[loop]
    with pytest.raises(ValueError, match="must be finite"):
        loop.learn_batch(loop.last_features[None, None, :], torch.tensor([[103]]),
                         token_ids=[101, 102, 103], outs_window=[[out]],
                         modulators={"da": "bad"})
    assert sha(m) == before and data_sha256(loop.export_state_dict()) == loop_before
    assert receipt is _PREDICTIONS[loop] and not getattr(out, "_credit_used", False)

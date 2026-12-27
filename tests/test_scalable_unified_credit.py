"""Contracts for single-use prediction credit in the unified language loop."""
from __future__ import annotations

from types import MethodType

import pytest
import torch

from test_coincidence_sll import _loop, _out
from ziwago.cortex.spiking_language import SpikingLanguageLoop


def _capture_learning(loop):
    calls = []
    loop.ensure_tokens([17, 18])

    def capture(self, cortical_out, target_token, token_ids, task_modulation,
                modulators, *, coincidence=None):
        calls.append({"out": cortical_out, "target": target_token,
                      "ids": list(token_ids), "modulation": task_modulation,
                      "modulators": modulators, "coincidence": coincidence})
        return {"updated": True}

    loop._learn_token = MethodType(capture, loop)
    return calls


def test_coincidence_loop_uses_shared_learn_implementation_and_prediction_artifact():
    loop = _loop()
    assert loop.learn.__func__ is SpikingLanguageLoop.learn
    calls = _capture_learning(loop)
    ids = [17, 18]
    out = _out(onset=False)
    loop.last_features[64:128].copy_(torch.linspace(-1,1,64))
    prior = loop.last_features[64:128].clone()
    logits = loop.predict(out, ids)
    result = loop.learn(out, 17, ids, 1.0, {})

    assert result == {"updated": True}
    assert len(calls) == 1
    torch.testing.assert_close(calls[0]["coincidence"][0], prior)
    torch.testing.assert_close(calls[0]["coincidence"][1], logits)


def test_prediction_credit_is_single_use_even_at_same_tick():
    loop = _loop()
    calls = _capture_learning(loop)
    ids = [17, 18]
    out = _out(tick=1)
    loop.predict(out, ids)
    with pytest.raises((ValueError, RuntimeError)):
        loop.learn(_out(tick=1), 17, ids, 1.0, {})
    loop.learn(out, 17, ids, 1.0, {})
    with pytest.raises((ValueError, RuntimeError)):
        loop.learn(out, 17, ids, 1.0, {})
    assert len(calls) == 1


def test_role_calibration_must_still_match_the_observation_at_learn():
    from ziwago.cognition.language.role_product import fit_product
    loop = _loop()
    loop.select_onset_code("role-product")
    loop.role_basis = fit_product(torch.randn(5,2,64,generator=torch.Generator().manual_seed(88)))
    calls = _capture_learning(loop)
    out = _out()
    loop.predict(out, [17,18])
    loop.role_basis["scale"].mul_(2)
    with pytest.raises(ValueError,match="Changed weights"):
        loop.learn(out,17,[17,18])
    assert not calls
    out = _out(tick=2)
    loop.predict(out,[17,18])
    loop.learn(out,17,[17,18])
    assert len(calls)==1


@pytest.mark.parametrize("mutation", ["weights", "logits", "ids"])
def test_prediction_credit_rejects_mutated_or_reordered_artifact(mutation):
    loop = _loop()
    calls = _capture_learning(loop)
    ids = [17, 18]
    out = _out()
    logits = loop.predict(out, ids)
    if mutation == "weights":
        loop.w_projector.add_(0.25)
    elif mutation == "logits":
        logits.add_(0.25)
    else:
        ids.reverse()

    with pytest.raises((ValueError, RuntimeError)):
        loop.learn(out, 17, ids, 1.0, {})
    assert calls == []


def test_learn_rejects_forged_prior_or_logits_and_stale_output():
    loop = _loop()
    calls = _capture_learning(loop)
    ids = [17, 18]
    out = _out()
    loop.predict(out, ids)
    loop.last_features.add_(1.0)
    with pytest.raises((ValueError, RuntimeError)):
        loop.learn(out, 17, ids, 1.0, {})
    assert calls == []

    loop.predict(_out(tick=3), ids)
    with pytest.raises((ValueError, RuntimeError)):
        loop.learn(_out(tick=4), 17, ids, 1.0, {})
    assert calls == []


def test_stage_alias_validates_supplied_prior_and_logits():
    loop = _loop()
    calls = _capture_learning(loop)
    ids = [17, 18]
    out = _out()
    prior = loop.last_features[64:128].clone()
    logits = loop.predict(out, ids)
    assert loop.learn_prediction(out, 17, ids, logits, prior,
                                 task_modulation=1,modulators={}) == {"updated": True}
    assert len(calls) == 1

    out = _out(tick=3)
    prior = loop.last_features[64:128].clone()
    logits = loop.predict(out, ids)
    forged = logits.clone()
    forged[0] += 1.0
    with pytest.raises((ValueError, RuntimeError)):
        loop.learn_prediction(out, 17, ids, forged, prior, task_modulation=1, modulators={})
    with pytest.raises(ValueError):
        loop.learn_prediction(out, 17, ids, logits, prior+1, task_modulation=1, modulators={})
    assert len(calls) == 1


def test_step_learning_uses_the_same_prediction_credit_path():
    loop = _loop()
    calls = _capture_learning(loop)
    cortical = _out()
    cortical.spike_count_window = torch.ones(1,2)
    loop.step(cortical, token_ids=[17, 18], learn=True, target_token=17,
              cortical_step=lambda _: cortical)
    assert len(calls) == 1
    assert calls[0]["target"] == 17
    assert calls[0]["coincidence"] is not None


def test_restore_disallows_credit_even_if_clocks_repeat():
    loop = _loop()
    calls = _capture_learning(loop)
    state = loop.export_dynamic_state_dict()
    out = _out()
    loop.predict(out, loop.token_ids)
    # The current owner contract refuses to discard pending real credit.
    with pytest.raises(RuntimeError, match="outstanding SLL prediction credit"):
        loop.load_dynamic_state_dict(state)
    assert not calls
    assert loop.learn(out, 17)["updated"]
    assert len(calls) == 1
    loop.load_dynamic_state_dict(state)
    # Even if the old receipt clocks now repeat, it is not re-authorized.
    with pytest.raises((RuntimeError,ValueError), match="consumed|prediction credit"):
        loop.learn(out, 17)
    assert len(calls) == 1


def test_temporal_eligibility_cannot_be_substituted_after_prediction():
    loop = _loop()
    calls = _capture_learning(loop)
    out = _out()
    frame = out.zone_event_frames[0]
    frame.mesh_zonal_eligibility = torch.ones(2,128)
    loop.predict(out, loop.token_ids)
    frame.mesh_zonal_eligibility.zero_()
    with pytest.raises(ValueError):
        loop.learn(out, 17)
    assert not calls


def test_partial_vocabulary_is_rejected_before_advancing_cortex():
    loop = _loop()
    calls = _capture_learning(loop)
    with pytest.raises(ValueError,match="vocabulary"):
        loop.step(torch.zeros(64), [17], target_token=17, learn=True,
                  cortical_step=lambda _: pytest.fail("must not tick"))
    assert not calls


def test_population_forward_is_reused_and_cannot_cross_branches():
    from unittest.mock import patch
    loop = SpikingLanguageLoop(_loop().moe_cortex)
    loop.ensure_tokens([17,18])
    out = _out()
    with patch.object(loop, "_learn_token") as train:
        logits = loop.predict(out, loop.token_ids)
        loop.learn(out, 17)
        torch.testing.assert_close(train.call_args.kwargs["predicted"],logits)
        with pytest.raises(ValueError):
            loop.learn(out, 17)
        stale = _out()
        loop.predict(stale, loop.token_ids)
        loop.predict(_out(), loop.token_ids)
        with pytest.raises(ValueError):
            loop.learn(stale, 17)
        assert train.call_count == 1

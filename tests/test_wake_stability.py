"""Small CPU controls for the waking-state experiment."""
from unittest.mock import patch

import pytest
import torch

from tools.probes.wake.consolidate import consolidate, nuisance_axis, samples
from tools.probes.wake.run import drift
from ziwago.cortex.spiking_language import SpikingLanguageLoop


def make_loop():
    from test_wave36_prediction_provenance import fixture
    mesh, _, _ = fixture()
    loop = SpikingLanguageLoop(mesh, seed=13)
    loop.ensure_tokens(range(8))
    return loop


def history(loop):
    a, b, stop, offset = torch.eye(4, loop.d_features)
    return [{"a": (torch.stack([a+t*offset, stop]), (0, 2)),
             "b": (torch.stack([b+t*offset, stop]), (1, 2))} for t in (1., .5, 0.)]


def test_pairs_do_not_inflate_the_learning_dose():
    loop = make_loop()
    banks = history(loop)
    del banks[0]["a"]
    _, _, single, _ = samples(banks, ["a"], False)
    _, labels, multi, counts = samples(banks, ["a"], True)
    assert counts == {"a": 2, "b": 3} and len(labels) == 10
    assert float(single.sum()) == pytest.approx(float(multi.sum()))
    assert multi[:4].sum() == 3.
    with pytest.raises(ValueError, match="missing final"):
        samples(banks, ["other"], True)
    banks[1]["a"] = (banks[1]["a"][0], (1, 2))
    with pytest.raises(ValueError, match="inconsistent"):
        samples(banks, ["a"], True)


def test_same_cue_variation_is_removed_without_erasing_current_responses():
    loop = make_loop()
    banks = history(loop)
    axis, info = nuisance_axis(banks)
    assert info["max_overlap"] < 1e-6 and info["fraction"] == pytest.approx(1.)
    loop.set_decoder_axis(axis)
    for k, (x, _) in banks[-1].items():
        assert torch.equal(loop.decoder_input(x), x)
        d = drift(loop, x[0], banks[0][k][0][0])
        assert d["raw"] == 1 and d["deployed"] < 1e-6
    with pytest.raises(ValueError, match="no identifiable"):
        nuisance_axis([banks[-1]]*3)


def test_deployed_distance_retains_the_cost_of_changing_axes():
    loop = make_loop()
    x = torch.eye(1, loop.d_features)[0]
    loop.set_decoder_axis(x)
    change = drift(loop, x, x)
    assert change["raw"] == change["projected"] == 0.
    assert change["deployed"] == 1.


def test_axis_and_multi_state_fit_install_identical_columns_and_restore():
    loop = make_loop()
    banks = history(loop)
    original = loop.export_state_dict()
    before = loop.w_projector.clone()
    results = {}
    for mode in ("single", "multi", "stable"):
        loop.load_state_dict(original)
        assert getattr(loop, "decoder_axis", None) is None
        fit = consolidate(loop, banks, ["a"], mode)
        assert not fit["skip"] and 0 < fit["movement"] <= fit["cap"] + 1e-5
        assert torch.equal(loop.w_projector[:, 3:], before[:, 3:])
        assert fit["axis"] is None if mode != "stable" else fit["axis"]["pairs"] == 4
        for a, b in zip(fit["original"], fit["installed"]):
            if a > 0:
                assert b >= a/2
        results[mode] = fit
    assert results["multi"]["after"] == results["stable"]["after"]
    loop.load_state_dict(original)
    assert torch.equal(loop.w_projector, before)
    assert getattr(loop, "decoder_axis", None) is None


def test_rejects_unconfirmed_or_unsafe_change_before_installing():
    loop = make_loop()
    banks = history(loop)
    before = loop.w_projector.clone()
    for bad in ([], ["a", "a"], ["missing"]):
        with pytest.raises(ValueError):
            consolidate(loop, banks, bad, "stable")
    with patch("tools.probes.wake.consolidate.centered_update",
               return_value=torch.full((loop.d_features, 3), torch.nan)):
        with pytest.raises(RuntimeError):
            consolidate(loop, banks, ["a"], "stable")
    assert torch.equal(before, loop.w_projector)
    assert getattr(loop, "decoder_axis", None) is None

from types import SimpleNamespace

import pytest
import torch

from tools.benchmark_external_readout import compare, cost_model
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.cognition.language.external_readout import fit_external_readout


def make_loop(seed=19):
    loop = SpikingLanguageLoop(SimpleNamespace(n_columns=2, neurons_per_column=128), seed=seed)
    loop.ensure_tokens([41, 12, 97])
    return loop


def inputs(loop):
    x = torch.zeros(4, loop.d_features)
    x[0, 0] = 2.; x[0, 18] = 1.
    x[1, 0] = 1.; x[1, 19] = 1.
    x[2, 20] = 1.
    x[3, 21] = 1.
    y = torch.tensor([41, 12, 97, 41])
    return x, y, torch.ones_like(y, dtype=torch.bool)


def test_exact_objective_gradient_native_axis_and_source_immutable():
    loop = make_loop()
    axis = torch.zeros(loop.d_features); axis[0] = 1.
    loop.set_decoder_axis(axis)
    x, y, mask = inputs(loop)
    before = loop.w_projector.clone()
    original_features = loop.last_features.clone()
    original_generator = loop.generator.get_state().clone()
    original_updates = loop.total_updates
    # Full batch analytic update must match autograd on the native transform.
    expected = before.detach().clone().requires_grad_()
    target_cols = torch.tensor([loop.token_to_col[int(t)] for t in y])
    torch.nn.functional.cross_entropy(loop.decoder_input(x) @ expected, target_cols).backward()
    result = fit_external_readout(loop, x, y, mask, batch_size=4, learning_rate=.25)
    torch.testing.assert_close(result.weights, before - .25 * expected.grad, atol=1e-7, rtol=1e-6)
    assert torch.equal(loop.w_projector, before)
    assert torch.equal(loop.last_features, original_features)
    assert torch.equal(loop.generator.get_state(), original_generator)
    assert loop.total_updates == original_updates
    assert loop.token_ids == [41, 12, 97]
    assert result.report["learning_rule_id"] == "readout_mean_cross_entropy_v1"
    assert result.report["live_refinement_mode"] == "chemistry_gain_only"
    assert result.report["sequential_learning_parity_claimed"] is False
    assert torch.equal(result.weights[0, :], before[0, :])  # native removed axis


def test_single_position_batches_matches_sequential_readout_tolerance_not_claim():
    reference, loop = make_loop(), make_loop()
    x, y, mask = inputs(loop)
    reference.learning_rate = .1
    reference.learn_batch(x[None], y[None], token_ids=reference.token_ids)
    result = fit_external_readout(loop, x, y, mask, batch_size=1, learning_rate=.1)
    torch.testing.assert_close(result.weights, reference.w_projector, atol=1e-7, rtol=1e-5)
    # True minibatches are a different rule; no assertion of exact equality.
    batched = fit_external_readout(loop, x, y, mask, batch_size=4, learning_rate=.1)
    assert not torch.allclose(batched.weights, reference.w_projector)


def test_mask_does_not_admit_new_token_or_nonfinite_evidence():
    loop = make_loop()
    x, y, mask = inputs(loop)
    x[1] = torch.nan; y[1] = -9; mask[1] = False
    result = fit_external_readout(loop, x, y, mask, batch_size=100, max_logits_bytes=24)
    equivalent = fit_external_readout(loop, x[mask], y[mask], torch.ones(3, dtype=torch.bool),
                                     batch_size=1)
    torch.testing.assert_close(result.weights, equivalent.weights)
    assert result.report["masked_positions"] == 1
    assert result.report["effective_batch_size"] == 1
    mask[1] = True
    with pytest.raises(ValueError, match="outside fixed"):
        fit_external_readout(loop, x, y, mask)
    y[1] = 41
    with pytest.raises(ValueError, match="Non-finite"):
        fit_external_readout(loop, x, y, mask)
    x[1] = 0
    with pytest.raises(ValueError, match="zero evidence"):
        fit_external_readout(loop, x, y, mask)
    with pytest.raises(ValueError, match="No positions"):
        fit_external_readout(loop, x, y, torch.zeros_like(mask))


def test_loss_reduces_and_corridor_is_measured_after_fit():
    loop = make_loop()
    x, y, mask = inputs(loop)
    labels = torch.tensor([loop.token_to_col[int(t)] for t in y])
    before = torch.nn.functional.cross_entropy(x @ loop.w_projector, labels)
    result = fit_external_readout(loop, x, y, mask, epochs=20, batch_size=2,
                                  learning_rate=.3, norm_corridor=(.8, 1.2))
    after = torch.nn.functional.cross_entropy(x @ result.weights, labels)
    assert after < before
    assert result.report["norm_min"] >= .8 - 1e-6
    assert result.report["norm_max"] <= 1.2 + 1e-6


def test_benchmark_cost_does_not_substitute_unknowns():
    loop = make_loop()
    train = inputs(loop)
    before = loop.w_projector.clone()
    result = compare(loop, train, {"heldout": train}, epochs=2, batch_size=4, lr=.1)
    assert torch.equal(loop.w_projector, before)
    assert result["processed_training_event_positions"] == 8
    assert result["sequential"]["updates"] == 8
    assert result["before"]["heldout"]["positions"] == 4
    assert result["cost"]["total_seconds"] is None
    assert result["equivalent_rule_claimed"] is False
    complete = cost_model(2., capture_seconds=3., import_seconds=1., warmup_ticks=5,
                          seconds_per_tick=.5)
    assert complete["total_seconds"] == 8.5
    assert complete["fit_equivalent_tick_budget"] == 4
    assert complete["warmup_vs_fit_ratio"] == 1.25

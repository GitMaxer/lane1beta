"""Contracts for the learned partner trace retrieval gate."""

import pytest
import torch

from ziwago.cognition.language.partner_trace import (
    activation,
    counterpart,
    fit_gate,
    read_population,
    validate_gate,
)


def _separable_examples(n=256):
    g = torch.Generator().manual_seed(410)
    features = torch.randn(n, 512, generator=g)
    paired = features[:, 0] > 0
    features[:,0]=2*paired.float()-1
    return features, paired


def test_fit_gate_separates_signal_and_is_order_independent():
    features, paired = _separable_examples()
    first = fit_gate(features, paired, 0.01)
    order = torch.randperm(len(features), generator=torch.Generator().manual_seed(9))
    second = fit_gate(features[order], paired[order], 0.01)
    torch.testing.assert_close(first, second, rtol=1e-10, atol=1e-10)
    probe, truth = _separable_examples(64)
    probe[:,1:]=probe[:,1:].roll(7,0)
    assert torch.equal(activation(probe,first)>0.5,truth)


def test_fit_gate_ignores_features_after_127():
    features, paired = _separable_examples()
    baseline = fit_gate(features, paired, 0.1)
    changed = features.clone()
    changed[:, 128:] = torch.randn(changed[:, 128:].shape,
                                    generator=torch.Generator().manual_seed(77)) * 1e5
    torch.testing.assert_close(fit_gate(changed, paired, 0.1), baseline)


@pytest.mark.parametrize("bad", [torch.zeros(128), torch.full((129,), float("nan")),
                                  torch.zeros(129, dtype=torch.float32)])
def test_validate_gate_rejects_invalid_gate(bad):
    with pytest.raises(ValueError):
        validate_gate(bad)


def test_counterpart_is_repeatable_and_does_not_mutate_input():
    vector = torch.arange(128, dtype=torch.float32)
    original = vector.clone()
    a, b = counterpart(vector), counterpart(vector)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(counterpart(a), vector)
    torch.testing.assert_close(vector, original)
    torch.testing.assert_close(a, torch.cat((vector[:64], -vector[64:])))


def test_read_population_no_trace_and_no_signal():
    features = torch.randn(600)
    gate = torch.zeros(129, dtype=torch.float64)
    gate[-1] = 1.0
    zero = torch.zeros(128)
    expected = features[384:512].clone()
    torch.testing.assert_close(read_population(features, zero, gate), expected)
    trace = torch.ones(128)
    torch.testing.assert_close(read_population(features, trace, gate), trace)
    torch.testing.assert_close(features[384:512], expected)


@pytest.mark.parametrize("features,paired,ridge", [
    (torch.zeros(4,128),torch.tensor([True,False,True,False]),1.0),
    (torch.zeros(4, 127), torch.tensor([True, False, True, False]), 1.0),
    (torch.ones(4, 128), torch.ones(4, dtype=torch.bool), 1.0),
    (torch.ones(4, 128), torch.zeros(4, dtype=torch.bool), 1.0),
    (torch.tensor([[float("nan")] + [1.0] * 127] * 4),
     torch.tensor([True, False, True, False]), 1.0),
    (torch.ones(4, 128), torch.tensor([True, False]), 1.0),
    (torch.ones(4, 128), torch.tensor([True, False, True, False]), 0.0),
])
def test_fit_gate_rejects_invalid_training_data(features, paired, ridge):
    with pytest.raises(ValueError):
        fit_gate(features, paired, ridge)

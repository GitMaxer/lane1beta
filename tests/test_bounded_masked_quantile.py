import torch

from ziwago.core.synapse import bounded_masked_quantile


def test_bounded_masked_quantile_matches_exact_for_small_dense_mask():
    values = torch.tensor([-4.0, 1.0, -3.0, 2.0, -2.0, 3.0])
    mask = torch.tensor([True, False, True, True, False, True])
    expected = torch.quantile(values[mask].abs(), 0.75).item()

    actual = bounded_masked_quantile(values, mask, 0.75, max_samples=32)

    assert actual == expected


def test_bounded_masked_quantile_sampling_is_deterministic_and_bounded():
    generator = torch.Generator().manual_seed(20)
    values = torch.randn(100_000, generator=generator)
    mask = torch.rand(100_000, generator=generator) > 0.25

    first = bounded_masked_quantile(values, mask, 0.90, max_samples=2_000)
    second = bounded_masked_quantile(values, mask, 0.90, max_samples=2_000)

    assert first == second
    assert abs(first - torch.quantile(values[mask].abs(), 0.90).item()) < 0.06


def test_bounded_masked_quantile_empty_mask_returns_zero():
    actual = bounded_masked_quantile(torch.ones(8), torch.zeros(8, dtype=torch.bool), 0.9)
    assert actual == 0.0

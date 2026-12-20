import pytest
import torch

from ziwago.cognition.language.local_projector import preserve_contrasts


def test_preserve_contrasts_keeps_old_differences_and_new_mean():
    previous = torch.tensor([[1.0, 3.0], [-2.0, 2.0]], dtype=torch.float64)
    expanded = torch.tensor([[10.0, 14.0, 7.0], [4.0, 8.0, -3.0]], dtype=torch.float64)
    previous_before = previous.clone()
    expanded_before = expanded.clone()

    result = preserve_contrasts(previous, expanded)

    assert result.shape == expanded.shape
    assert result.dtype == expanded.dtype
    assert torch.allclose(result[:, :2].mean(dim=1), expanded[:, :2].mean(dim=1))
    assert torch.allclose(result[:, 0] - result[:, 1], previous[:, 0] - previous[:, 1])
    assert torch.equal(result[:, 2:], expanded[:, 2:])
    assert torch.equal(previous, previous_before)
    assert torch.equal(expanded, expanded_before)


@pytest.mark.parametrize("previous,expanded", [
    (torch.zeros((2, 2)), torch.zeros((3, 3))),  # different feature width
    (torch.zeros((2, 3)), torch.zeros((2, 3))),  # no newly added column
    (torch.tensor([[0.0, float("nan")]]), torch.zeros((1, 3))),
    (torch.zeros((1, 2), dtype=torch.float32), torch.zeros((1, 3), dtype=torch.float64)),
])
def test_preserve_contrasts_rejects_invalid_matrices(previous, expanded):
    with pytest.raises(ValueError):
        preserve_contrasts(previous, expanded)

"""Contract tests for the voice state consistency Gram matrix."""

import pytest
import torch

from tools.voice_state_consistency import consistency_gram, matched_controls


def test_control_keeps_label_and_changes_every_association():
    labels = [2,3,3,2,2,3]
    order = matched_controls(labels)
    assert sorted(order) == list(range(len(labels)))
    assert all(i != j and labels[i] == labels[j] for i,j in enumerate(order))
    with pytest.raises(ValueError, match="Singleton"):
        matched_controls([1,1,2])


def test_update_energy_only_penalizes_unstable_choices():
    x = torch.tensor([[1.,2.,3.],[4.,5.,6.]])
    y = torch.tensor([[1.,1.,1.],[4.,4.,4.]])
    w = torch.eye(3, dtype=torch.float64)
    penalty = consistency_gram(x,y)
    torch.testing.assert_close(torch.trace(w.T @ penalty @ w), (((x-y).double() @ w)**2).sum())
    assert (penalty @ w[:,0]).count_nonzero() == 0


def test_consistency_gram_equals_sum_of_rowwise_outer_products():
    cold = torch.tensor([[1.0, 2.0, -1.0], [3.0, -2.0, 0.5]], dtype=torch.float32)
    warm = torch.tensor([[0.5, 1.0, 2.0], [-1.0, 1.0, 2.0]], dtype=torch.float32)

    actual = consistency_gram(cold, warm)
    delta = cold.double() - warm.double()
    expected = sum((row[:, None] @ row[None, :] for row in delta),
                   torch.zeros(3, 3, dtype=torch.float64))

    assert actual.dtype == torch.float64
    torch.testing.assert_close(actual, expected)


def test_consistency_gram_is_zero_for_identical_states():
    state = torch.tensor([[1.0, -2.0], [0.5, 3.0]], dtype=torch.float64)
    result = consistency_gram(state, state.clone())
    torch.testing.assert_close(result, torch.zeros(2, 2, dtype=torch.float64))


def test_consistency_gram_is_invariant_to_joint_row_permutation_and_symmetric():
    cold = torch.tensor([[1.0, 2.0], [3.0, 1.0], [-2.0, 4.0]])
    warm = torch.tensor([[0.0, 1.0], [2.0, -1.0], [1.0, 3.0]])
    permutation = torch.tensor([2, 0, 1])

    gram = consistency_gram(cold, warm)
    reordered = consistency_gram(cold[permutation], warm[permutation])
    swapped = consistency_gram(warm, cold)

    torch.testing.assert_close(reordered, gram)
    torch.testing.assert_close(swapped, gram)
    torch.testing.assert_close(gram, gram.T)


def test_consistency_gram_does_not_mutate_inputs():
    cold = torch.tensor([[1.0, 2.0], [3.0, -1.0]])
    warm = torch.tensor([[0.0, 4.0], [-2.0, 1.0]])
    cold_before = cold.clone()
    warm_before = warm.clone()

    consistency_gram(cold, warm)

    torch.testing.assert_close(cold, cold_before)
    torch.testing.assert_close(warm, warm_before)


@pytest.mark.parametrize(
    ("cold", "warm"),
    [
        (torch.ones(2, 3), torch.ones(3, 3)),
        (torch.empty(0, 3), torch.empty(0, 3)),
        (torch.tensor([[1.0, 0.0], [0.0, 0.0]]), torch.ones(2, 2)),
        (torch.tensor([[1.0, float("nan")]]), torch.ones(1, 2)),
        (torch.ones(1, 2), torch.tensor([[float("nan"), 1.0]])),
    ],
)
def test_consistency_gram_rejects_invalid_inputs(cold, warm):
    with pytest.raises(ValueError):
        consistency_gram(cold, warm)


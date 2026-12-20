from __future__ import annotations

import pytest
import torch

import tools.scalable_reduce as reduce
from tools.scalable_assess import PackedDecoder


def _model(active, weights, unseen, ids=None):
    ids = ids or list(range(weights.shape[1] + 2))
    return {
        "format": "zsl-1",
        "ids": ids,
        "basis": {"features": weights.shape[0]},
        "active": torch.tensor(active, dtype=torch.long),
        "W": weights,
        "counts": torch.ones(len(active), dtype=torch.long),
        "unseen": unseen,
    }


def _assert_matches_dense(model, x, y):
    packed = PackedDecoder(model)
    dense = reduce.unpack(model, "cpu")
    logits = x @ dense
    expected_nll = logits.logsumexp(1) - logits.gather(1, y[:, None])[:, 0]
    pred, nll = packed.predict(x, y)
    assert packed.width == len(model["active"]) + int(len(model["active"]) < dense.shape[1])
    assert torch.equal(pred, logits.argmax(1))
    torch.testing.assert_close(nll, expected_nll)


def test_partial_support_scores_shared_unseen_and_tie_uses_earliest_vocab_id():
    # Unseen columns occupy noncontiguous vocabulary positions. Their shared
    # score ties the supported column; argmax must still pick vocabulary index 0.
    model = _model([1, 3], torch.tensor([[2.0, 0.0], [0.0, 2.0]]),
                   torch.tensor([[1.0], [1.0]]), ids=[20, 10, 30, 40, 50])
    x = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    y = torch.tensor([0, 4])
    _assert_matches_dense(model, x, y)


def test_dense_support_has_no_extra_common_column():
    model = _model([0, 1, 2], torch.tensor([[1.0, -1.0, 0.5], [0.0, 2.0, -2.0]]),
                   torch.zeros((2, 1)), ids=[9, 8, 7])
    x = torch.tensor([[2.0, 1.0], [-1.0, 0.5]])
    y = torch.tensor([0, 2])
    _assert_matches_dense(model, x, y)
    assert PackedDecoder(model).width == 3


def test_common_column_between_known_columns_preserves_true_class():
    model = _model([0, 3], torch.tensor([[2., -1.], [1., 0.]]),
                   torch.tensor([[0.], [1.]]))
    _assert_matches_dense(model, torch.tensor([[0., 1.], [-1., 1.], [1., 0.]]),
                          torch.tensor([3, 2, 0]))


def test_silent_zero_input_matches_dense_tie_behavior_and_nll():
    model = _model([2], torch.tensor([[3.0], [-4.0]]),
                   torch.tensor([[0.0], [0.0]]), ids=[4, 5, 6, 7])
    x = torch.zeros((2, 2))
    y = torch.tensor([3, 1])
    _assert_matches_dense(model, x, y)


@pytest.mark.parametrize("change", ["active", "counts", "unseen", "W", "ids"])
def test_invalid_layout_is_rejected(change):
    model = _model([1], torch.tensor([[2.0], [3.0]]), torch.zeros((2, 1)), ids=[0, 1, 2])
    if change == "active":
        model["active"] = torch.tensor([3])
    elif change == "counts":
        model["counts"] = torch.tensor([0])
    elif change == "unseen":
        model["unseen"] = torch.zeros((3, 1))
    elif change == "W":
        model["W"] = torch.zeros((3, 1))
    else:
        model["ids"] = [0, 0, 2]
    with pytest.raises(ValueError):
        PackedDecoder(model)

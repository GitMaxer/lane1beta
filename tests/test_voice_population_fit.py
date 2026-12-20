"""Contract tests for fitting a local population block of voice weights."""

import pytest
import torch

from tools.voice_population_fit import fit_block


def centered_onehot(ids, k, *, dtype=torch.float64):
    labels = torch.nn.functional.one_hot(torch.as_tensor(ids), num_classes=k).to(dtype)
    return labels - 1.0 / k


def make_stats(x_old, ids, k, ridge):
    gram = x_old.T @ x_old
    raw_cross = x_old.T @ torch.nn.functional.one_hot(
        torch.as_tensor(ids), num_classes=k
    ).to(x_old.dtype)
    return {"gram": gram, "cross": raw_cross, "ids": list(range(k)), "ridge": ridge}


def independent_reference(w, stats, x_old, old_labels, x_new, targets, sl):
    """Solve the stated ridge objective directly from the synthetic examples."""
    k = w.shape[1]
    # fit_block receives old-data sufficient statistics; this independent
    # oracle retains the synthetic design used to construct them.
    x_all = torch.cat((x_old, x_new), dim=0)
    y_all = torch.cat(
        (centered_onehot(old_labels, k), centered_onehot(targets, k)), dim=0
    )
    frozen = torch.ones(w.shape[0], dtype=torch.bool)
    frozen[sl] = False
    residual_targets = y_all - x_all[:, frozen] @ w[frozen]
    design = x_all[:, sl]
    ridge_eye = torch.eye(design.shape[1], dtype=w.dtype, device=w.device)
    augmented_x = torch.cat((design, stats["ridge"] ** 0.5 * ridge_eye), dim=0)
    augmented_y = torch.cat(
        (residual_targets, torch.zeros(design.shape[1], k, dtype=w.dtype)), dim=0
    )
    fitted = torch.linalg.lstsq(augmented_x, augmented_y).solution
    expected = w.clone()
    expected[sl] = fitted
    return expected


def test_fit_block_matches_independent_centered_ridge_lstsq_and_preserves_inputs():
    dtype = torch.float64
    x_old = torch.tensor(
        [[1.0, 0.0, 2.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0], [2.0, 0.0, 1.0]],
        dtype=dtype,
    )
    old_ids = [0, 1, 2, 1]
    x_new = torch.tensor([[0.5, 1.5, 0.0], [1.0, 0.0, 1.0]], dtype=dtype)
    targets = [2, 0]
    w = torch.tensor(
        [[0.8, -0.3, 0.2], [0.1, 0.9, -0.4], [-0.5, 0.2, 0.7]], dtype=dtype
    )
    ridge = 0.35
    stats = make_stats(x_old, old_ids, w.shape[1], ridge)
    original_w = w.clone()
    original_x = x_new.clone()
    original_stats = {key: value.clone() if isinstance(value, torch.Tensor) else list(value) if isinstance(value, list) else value
                      for key, value in stats.items()}
    sl = slice(1, 3)

    actual = fit_block(w, stats, x_new, targets, sl)
    expected = independent_reference(w, stats, x_old, old_ids, x_new, targets, sl)

    assert actual is not w
    torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-9)
    torch.testing.assert_close(w, original_w)
    torch.testing.assert_close(x_new, original_x)
    torch.testing.assert_close(stats["gram"], original_stats["gram"])
    torch.testing.assert_close(stats["cross"], original_stats["cross"])
    assert stats["ids"] == original_stats["ids"]
    assert stats["ridge"] == original_stats["ridge"]


def test_fit_block_accepts_full_row_slice():
    dtype = torch.float64
    x_old = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=dtype)
    w = torch.tensor([[0.2, -0.1], [0.4, 0.3]], dtype=dtype)
    stats = make_stats(x_old, [0, 1, 0], 2, 0.1)
    x_new = torch.tensor([[0.5, 1.0]], dtype=dtype)
    result = fit_block(w, stats, x_new, [1], slice(0, 2))
    expected = independent_reference(w, stats, x_old, [0,1,0], x_new, [1], slice(0,2))
    torch.testing.assert_close(result, expected)
    assert result.shape == w.shape
    torch.testing.assert_close(w, torch.tensor([[0.2, -0.1], [0.4, 0.3]], dtype=dtype))


@pytest.mark.parametrize("bad_x", [
    torch.tensor([[float("nan"), 0.0]], dtype=torch.float64),
    torch.tensor([[float("inf"), 0.0]], dtype=torch.float64),
])
def test_fit_block_rejects_nonfinite_new_examples(bad_x):
    w = torch.zeros(2, 2, dtype=torch.float64)
    x_old = torch.eye(2, dtype=torch.float64)
    stats = make_stats(x_old, [0, 1], 2, 0.1)
    with pytest.raises(ValueError):
        fit_block(w, stats, bad_x, [0], slice(0, 1))


def test_fit_block_rejects_unknown_target_token():
    w = torch.zeros(2, 2, dtype=torch.float64)
    x_old = torch.eye(2, dtype=torch.float64)
    stats = make_stats(x_old, [0, 1], 2, 0.1)
    with pytest.raises(ValueError):
        fit_block(w, stats, torch.ones(1, 2, dtype=torch.float64), [2], slice(0, 1))


import pytest
import torch

from ziwago.cognition.language.role_product import fit_transport, transport


def _orthogonal_pairs(dtype=torch.float64):
    canonical = torch.eye(64, dtype=dtype)[:2].clone()
    variants = torch.eye(64, dtype=dtype)[2:4].clone()
    return canonical, variants


def test_fit_transport_matches_manual_orthogonal_ridge_solution():
    canonical, variants = _orthogonal_pairs()

    correction = fit_transport(canonical, variants, ridge=1.0)

    expected = torch.zeros((64, 64), dtype=torch.float64)
    expected[2, 0] = 0.5
    expected[3, 1] = 0.5
    # The correction minimizes ||Y + Y @ delta - X||² + ||delta||².
    # For orthogonal rows it is (target - source) / 2.
    expected[2, 2] = -0.5
    expected[3, 3] = -0.5
    assert correction.dtype == torch.float64
    torch.testing.assert_close(correction, expected, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(canonical @ correction,
                               torch.zeros_like(canonical), rtol=0.0, atol=1e-12)


def test_transport_maps_variant_toward_role_and_preserves_input_dtype():
    canonical, variants = _orthogonal_pairs()
    correction = fit_transport(canonical, variants, ridge=1.0)
    u = variants[0].to(torch.float32)

    result = transport(u, correction)

    expected = torch.zeros(64, dtype=torch.float32)
    expected[0] = 2 ** -0.5
    expected[2] = 2 ** -0.5
    assert result.dtype == u.dtype
    torch.testing.assert_close(result, expected, rtol=1e-6, atol=1e-7)
    assert result.norm().item() == pytest.approx(1.0)


def test_transport_returns_zero_for_zero_input():
    canonical, variants = _orthogonal_pairs()
    correction = fit_transport(canonical, variants, ridge=1.0)

    result = transport(torch.zeros(64, dtype=torch.float32), correction)

    assert result.shape == (64,)
    assert result.dtype == torch.float32
    assert torch.count_nonzero(result).item() == 0


def test_fit_transport_is_invariant_to_joint_pair_permutation():
    canonical, variants = _orthogonal_pairs()
    correction = fit_transport(canonical, variants, ridge=1.0)
    permutation = torch.tensor([1, 0])

    permuted = fit_transport(canonical[permutation], variants[permutation], ridge=1.0)

    torch.testing.assert_close(permuted, correction, rtol=1e-12, atol=1e-12)


def test_identical_canonical_and_variant_rows_need_no_correction():
    canonical, _ = _orthogonal_pairs()

    correction = fit_transport(canonical, canonical.clone(), ridge=1.0)

    torch.testing.assert_close(correction, torch.zeros((64, 64), dtype=torch.float64),
                               rtol=0.0, atol=1e-12)
    torch.testing.assert_close(canonical @ correction,
                               torch.zeros_like(canonical), rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("ridge", [0.0, -1.0, -1e-6])
def test_fit_transport_rejects_nonpositive_ridge(ridge):
    canonical, variants = _orthogonal_pairs()
    with pytest.raises(ValueError):
        fit_transport(canonical, variants, ridge=ridge)


def test_fit_transport_rejects_mismatched_shapes():
    canonical, variants = _orthogonal_pairs()
    with pytest.raises(ValueError):
        fit_transport(canonical, variants[:1], ridge=1.0)


def test_fit_transport_rejects_nonfinite_rows():
    canonical, variants = _orthogonal_pairs()
    variants[0, 7] = float("nan")
    with pytest.raises(ValueError):
        fit_transport(canonical, variants, ridge=1.0)


"""Regression tests for anchor-protected, rank-limited role transport."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from ziwago.cognition.language.role_product import fit_shared_transport


def _basis_rows(*indices):
    out = torch.zeros((len(indices), 64), dtype=torch.float64)
    for row, index in enumerate(indices):
        out[row, index] = 1.0
    return out


def _closed_form(canonical, variants, anchors, ridge, rank):
    """Independent statement of the constrained ridge solution in the API."""
    delta = canonical - variants
    _, _, vh = torch.linalg.svd(delta, full_matrices=False)
    directions = vh[:rank].T
    projected_observations = torch.cat((variants, anchors), dim=0) @ directions
    projected_targets = torch.cat((delta, torch.zeros_like(anchors)), dim=0) @ directions
    gram = projected_observations.T @ projected_observations
    gram = gram + ridge * torch.eye(rank, dtype=torch.float64)
    return directions @ torch.linalg.solve(
        gram, projected_observations.T @ projected_targets
    ) @ directions.T


def test_shared_transport_matches_anchor_augmented_rank_one_ridge_solution():
    # Both teaching pairs share the same identifiable displacement. The anchor
    # contributes observation mass to the solve, but has a zero target.
    canonical = _basis_rows(0, 0)
    variants = _basis_rows(1, 1)
    anchors = _basis_rows(2, 3, 4)
    ridge = 0.75

    actual = fit_shared_transport(canonical, variants, anchors, ridge, rank=1)

    expected = _closed_form(canonical, variants, anchors, ridge, rank=1)
    assert actual.shape == (64, 64)
    assert actual.dtype == torch.float64
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    # The returned operator is confined to the selected difference subspace.
    _, _, vh = torch.linalg.svd(canonical - variants, full_matrices=False)
    direction = vh[0]
    torch.testing.assert_close(actual, direction[:, None] @ (direction[None, :] @ actual),
                               rtol=1e-12, atol=1e-12)


def test_shared_transport_changes_when_anchor_evidence_changes():
    canonical = _basis_rows(0, 0)
    variants = _basis_rows(1, 1)
    anchor_near_variant = _basis_rows(1)
    anchor_orthogonal = _basis_rows(2)

    near = fit_shared_transport(canonical, variants, anchor_near_variant, 1.0, rank=1)
    orthogonal = fit_shared_transport(canonical, variants, anchor_orthogonal, 1.0, rank=1)

    assert not torch.allclose(near, orthogonal)
    torch.testing.assert_close(near, _closed_form(canonical, variants, anchor_near_variant,
                                                  1.0, 1), rtol=1e-12, atol=1e-12)


def test_shared_transport_is_invariant_to_joint_pair_permutation():
    canonical = _basis_rows(0, 0, 0)
    variants = _basis_rows(1, 1, 1)
    anchors = _basis_rows(2, 3)
    expected = fit_shared_transport(canonical, variants, anchors, 0.5, rank=1)

    permutation = torch.tensor([2, 0, 1])
    actual = fit_shared_transport(canonical[permutation], variants[permutation],
                                  anchors, 0.5, rank=1)

    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_shared_transport_rejects_ambiguous_rank_cutoff():
    # Orthogonal, equal-magnitude difference vectors make the rank-1 boundary
    # non-identifiable: either singular direction could be selected.
    canonical = _basis_rows(0, 1)
    variants = _basis_rows(2, 3)
    with pytest.raises(ValueError):
        fit_shared_transport(canonical, variants, _basis_rows(4), 1.0, rank=1)


def test_shared_transport_rejects_zero_singular_component_inside_selected_rank():
    canonical = _basis_rows(0, 0)
    variants = _basis_rows(1, 1)
    with pytest.raises(ValueError):
        fit_shared_transport(canonical, variants, _basis_rows(2), 1.0, rank=2)


@pytest.mark.parametrize("bad_rank", [0, -1, 65])
def test_shared_transport_rejects_rank_outside_matrix_dimensions(bad_rank):
    canonical = _basis_rows(0, 0)
    variants = _basis_rows(1, 1)
    with pytest.raises(ValueError):
        fit_shared_transport(canonical, variants, _basis_rows(2), 1.0, rank=bad_rank)


@pytest.mark.parametrize("bad_ridge", [0.0, -1.0, float("nan"), float("inf")])
def test_shared_transport_rejects_nonpositive_or_nonfinite_ridge(bad_ridge):
    canonical = _basis_rows(0, 0)
    variants = _basis_rows(1, 1)
    with pytest.raises(ValueError):
        fit_shared_transport(canonical, variants, _basis_rows(2), bad_ridge, rank=1)


def test_shared_transport_rejects_invalid_or_unnormalized_observations():
    canonical = _basis_rows(0, 0)
    variants = _basis_rows(1, 1)
    anchors = _basis_rows(2)
    cases = [
        (canonical[:1], variants[:1], anchors),
        (canonical, variants[:1], anchors),
        (canonical, variants, torch.empty((0, 64), dtype=torch.float64)),
        (canonical, variants, torch.zeros((1, 63), dtype=torch.float64)),
        (canonical * 2.0, variants, anchors),
        (canonical, variants, anchors * 2.0),
        (canonical, variants.clone(), anchors),
    ]
    cases[-1][1][0, 0] = float("nan")
    for x, y, a in cases:
        with pytest.raises(ValueError):
            fit_shared_transport(x, y, a, 1.0, rank=1)


def test_base_profile_without_statistics_fails_before_fit_mutates_core():
    from tools import mesh_voice

    sentinel = torch.tensor([3.0], dtype=torch.float64)
    core = SimpleNamespace(sentinel=sentinel)
    base = {"format": "mesh-voice-2", "ids": [17], "W": torch.ones((1, 1))}
    original = sentinel.clone()

    # If the guard moves below any encoding, restore, or fit setup, the minimal
    # core will raise a different exception (or a patched mutator will record it).
    with patch.object(mesh_voice, "restore", side_effect=AssertionError("restore ran"),
                      create=True), \
         patch.object(mesh_voice, "imprint", side_effect=AssertionError("imprint ran"),
                      create=True):
        with pytest.raises(ValueError, match="inference-only"):
            mesh_voice.fit(core, {}, [("question", "answer")], base)

    torch.testing.assert_close(core.sentinel, original)


def test_full_sensor_can_read_orthogonal_context_but_only_write_in_change_span():
    # Equal, opposite displacements, distinct unchanged coordinates.
    # The displacement alone cannot tell these two histories apart at zero
    # projection. A full input can read which context accompanies the change.
    a, b, c, d = _basis_rows(0, 1, 2, 3)
    x = torch.stack([a + c, b + d]) / 2**0.5
    y = torch.stack([b + c, a + d]) / 2**0.5
    anchors = _basis_rows(4, 5)
    delta = fit_shared_transport(x, y, anchors, 1., rank=1, full_sensor=True)
    limited = fit_shared_transport(x, y, anchors, 1., rank=1)
    # Two orthonormal input rows, displacement rank one, unit ridge.
    torch.testing.assert_close(delta, y.T @ (x-y) / 2)
    torch.testing.assert_close(c @ delta, (a-b) / 4)
    torch.testing.assert_close(c @ limited, torch.zeros_like(c))
    torch.testing.assert_close(delta @ c, torch.zeros_like(c))
    torch.testing.assert_close(delta @ d, torch.zeros_like(d))
    assert torch.linalg.matrix_rank(delta) == 1

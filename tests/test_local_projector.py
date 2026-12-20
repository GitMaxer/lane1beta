"""Lightweight regressions for the streaming local projector fit."""

from types import SimpleNamespace

import pytest
import torch

from ziwago.cognition.language.local_projector import LocalProjector


IDS = (17, 29, 43)


def _loop(feature, *, event=True, token_ids=IDS, initial=None):
    width = feature.numel()
    return SimpleNamespace(
        token_ids=list(token_ids), d_features=width, last_features=feature,
        last_spike_nonzero=event,
        w_projector=(torch.full((width, len(token_ids)), 7.0)
                     if initial is None else initial.clone()),
    )


def test_streaming_fit_matches_v7_dual_ridge_with_centered_targets():
    ridge = 0.07
    features = torch.tensor([
        [1.0, 0.0, 0.5, -0.5],
        [0.0, 1.0, 0.5, 0.5],
        [1.0, 1.0, -0.5, 0.0],
        [-1.0, 0.5, 1.0, 0.0],
        [0.25, -0.5, 0.0, 1.0],
        [0.5, 0.25, -1.0, 0.5],
    ], dtype=torch.float64)
    targets = [17, 29, 43, 17, 29, 43]
    loop = _loop(torch.zeros(4, dtype=torch.float64),
                 initial=torch.zeros(4, len(IDS), dtype=torch.float64))
    projector = LocalProjector(4, IDS, ridge=ridge)

    for feature, target in zip(features, targets):
        loop.last_features = feature
        assert projector.observe(loop, target)
    projector.commit(loop)

    y = torch.eye(len(IDS), dtype=torch.float64)[[
        IDS.index(target) for target in targets
    ]]
    y -= 1.0 / len(IDS)
    # V7's dual ridge solve: Xᵀ (XXᵀ + λI)⁻¹ Y_centered.
    expected = features.T @ torch.linalg.solve(
        features @ features.T + ridge * torch.eye(len(features), dtype=torch.float64), y)
    torch.testing.assert_close(loop.w_projector.double(), expected, rtol=1e-8, atol=1e-8)


def test_observe_rejects_wrong_vocabulary_order_and_unknown_target():
    projector = LocalProjector(2, IDS)
    wrong_order = _loop(torch.tensor([1.0, 0.0]), token_ids=(29, 17, 43))
    with pytest.raises(ValueError, match="vocabulary order"):
        projector.observe(wrong_order, 17)

    loop = _loop(torch.tensor([1.0, 0.0]))
    with pytest.raises(ValueError):
        projector.observe(loop, 999)


def test_eventless_observation_is_skipped_without_accumulating_support():
    projector = LocalProjector(2, IDS)
    loop = _loop(torch.tensor([1.0, 0.0]), event=False)

    assert projector.observe(loop, 17) is False
    assert torch.count_nonzero(projector.gram) == 0
    assert torch.count_nonzero(projector.cross) == 0
    assert torch.count_nonzero(projector.counts) == 0


@pytest.mark.parametrize("feature", [
    torch.tensor([float("nan"), 1.0]),
    torch.tensor([float("inf"), 1.0]),
    torch.zeros(2),
])
def test_invalid_event_features_are_rejected_without_accumulating(feature):
    projector = LocalProjector(2, IDS)
    loop = _loop(feature)

    with pytest.raises(ValueError, match="representation"):
        projector.observe(loop, 17)
    assert torch.count_nonzero(projector.gram) == 0
    assert torch.count_nonzero(projector.cross) == 0
    assert torch.count_nonzero(projector.counts) == 0


def test_empty_or_incomplete_support_fails_commit_without_changing_weights():
    initial = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    loop = _loop(torch.tensor([1.0, 0.0]), initial=initial)
    projector = LocalProjector(2, IDS)

    with pytest.raises(ValueError, match="support"):
        projector.commit(loop)
    assert torch.equal(loop.w_projector, initial)

    assert projector.observe(loop, 17)
    with pytest.raises(ValueError, match="support"):
        projector.commit(loop)
    assert torch.equal(loop.w_projector, initial)


def test_resume_after_vocabulary_expansion_matches_one_pass_final_vocabulary():
    final_ids = (17, 29, 43)
    rows = [
        (torch.tensor([1.0, 0.0, 0.5]), 17),
        (torch.tensor([0.0, 1.0, 0.5]), 29),
        (torch.tensor([1.0, 1.0, -0.5]), 17),
        (torch.tensor([-1.0, 0.5, 1.0]), 29),
        (torch.tensor([0.25, -0.5, 0.0]), 43),
        (torch.tensor([0.5, 0.25, -1.0]), 17),
    ]
    ridge = 0.03

    old_loop = _loop(torch.zeros(3), token_ids=final_ids[:2],
                     initial=torch.zeros(3, 2))
    old_fit = LocalProjector(3, final_ids[:2], ridge=ridge)
    for feature, target in rows[:4]:
        old_loop.last_features = feature
        old_fit.observe(old_loop, target)
    checkpoint = old_fit.state_dict()

    expanded_loop = _loop(torch.zeros(3), token_ids=final_ids,
                          initial=torch.zeros(3, 3))
    resumed = LocalProjector.resume(expanded_loop, checkpoint)
    for feature, target in rows[4:]:
        expanded_loop.last_features = feature
        resumed.observe(expanded_loop, target)
    resumed.commit(expanded_loop)

    batch_loop = _loop(torch.zeros(3), token_ids=final_ids,
                       initial=torch.zeros(3, 3))
    batch = LocalProjector(3, final_ids, ridge=ridge)
    for feature, target in rows:
        batch_loop.last_features = feature
        batch.observe(batch_loop, target)
    batch.commit(batch_loop)

    torch.testing.assert_close(expanded_loop.w_projector, batch_loop.w_projector,
                               rtol=1e-6, atol=1e-6)


def test_resume_rejects_non_prefix_historical_vocabulary_order():
    old = LocalProjector(2, (17, 29))
    loop = _loop(torch.tensor([1.0, 0.0]), token_ids=(17, 29))
    old.observe(loop, 17)
    loop.last_features = torch.tensor([0.0, 1.0])
    old.observe(loop, 29)
    expanded = _loop(torch.zeros(2), token_ids=(29, 17, 43),
                     initial=torch.zeros(2, 3))

    with pytest.raises(ValueError, match="vocabulary"):
        LocalProjector.resume(expanded, old.state_dict())


def test_resume_rejects_corrupt_saved_statistics():
    old = LocalProjector(2, (17, 29))
    loop = _loop(torch.tensor([1.0, 0.0]), token_ids=(17, 29))
    old.observe(loop, 17)
    loop.last_features = torch.tensor([0.0, 1.0])
    old.observe(loop, 29)
    corrupted = old.state_dict()
    corrupted["cross"][0, 0] = float("nan")
    expanded = _loop(torch.zeros(2), token_ids=(17, 29, 43),
                     initial=torch.zeros(2, 3))

    with pytest.raises(ValueError, match="cross"):
        LocalProjector.resume(expanded, corrupted)

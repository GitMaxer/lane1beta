"""Transactional regressions for removing local-projector episode credit."""

from types import SimpleNamespace

import pytest
import torch

from ziwago.cognition.language.local_projector import LocalProjector


IDS = (17, 29, 43)


def _observe(projector, features, targets):
    loop = SimpleNamespace(token_ids=list(projector.ids), last_spike_nonzero=True)
    for feature, target in zip(features, targets, strict=True):
        loop.last_features = feature
        assert projector.observe(loop, target)


def _assert_same_stats(left, right):
    torch.testing.assert_close(left.gram, right.gram, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(left.cross, right.cross, rtol=0.0, atol=1e-12)
    assert torch.equal(left.counts, right.counts)


@pytest.mark.parametrize("reverse_episode", [False, True])
def test_retract_matches_fit_without_episode_and_preserves_later_examples(reverse_episode):
    pre_x = torch.tensor([
        [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
    ], dtype=torch.float32)
    pre_y = [17, 29, 43]
    episode_x = torch.tensor([
        [0.5, 0.5, 0.0], [0.25, 0.0, 0.75],
        [0.0, 0.5, 0.5], [0.75, 0.25, 0.0],
    ], dtype=torch.float32)
    episode_y = [17, 17, 29, 17]  # repeated target IDs must subtract rowwise
    post_x = torch.tensor([
        [0.5, -0.5, 0.5], [-0.25, 0.75, 0.5], [0.5, 0.5, 0.5],
    ], dtype=torch.float32)
    post_y = [29, 43, 17]
    observed_x = torch.cat((pre_x, episode_x, post_x))
    observed_y = pre_y + episode_y + post_y
    projector = LocalProjector(3, IDS, ridge=0.02)
    _observe(projector, observed_x, observed_y)

    retract_x = episode_x.flip(0) if reverse_episode else episode_x
    retract_y = list(reversed(episode_y)) if reverse_episode else episode_y
    projector.retract(retract_x, retract_y)

    reference = LocalProjector(3, IDS, ridge=0.02)
    _observe(reference, torch.cat((pre_x, post_x)), pre_y + post_y)
    _assert_same_stats(projector, reference)

    loop = SimpleNamespace(token_ids=list(IDS), w_projector=torch.zeros(3, len(IDS)))
    reference_loop = SimpleNamespace(token_ids=list(IDS), w_projector=torch.zeros(3, len(IDS)))
    projector.commit(loop)
    reference.commit(reference_loop)
    torch.testing.assert_close(loop.w_projector, reference_loop.w_projector,
                               rtol=1e-6, atol=1e-6)


def _populated_projector():
    projector = LocalProjector(3, IDS, ridge=0.01)
    features = torch.tensor([
        [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
        [0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5],
    ], dtype=torch.float32)
    targets = [17, 29, 43, 17, 29, 43]
    _observe(projector, features, targets)
    return projector


def _snapshot(projector):
    return projector.gram.clone(), projector.cross.clone(), projector.counts.clone()


def _assert_snapshot(projector, snapshot):
    gram, cross, counts = snapshot
    assert torch.equal(projector.gram, gram)
    assert torch.equal(projector.cross, cross)
    assert torch.equal(projector.counts, counts)


@pytest.mark.parametrize("features,targets", [
    (torch.empty((0, 3), dtype=torch.float32), []),
    (torch.ones((2, 2), dtype=torch.float32), [17, 29]),
    (torch.ones((2, 3), dtype=torch.float32), [17]),
    (torch.tensor([[float("nan"), 0.0, 1.0]]), [17]),
    (torch.ones((1, 3), dtype=torch.float32), [999]),
])
def test_invalid_retraction_leaves_all_statistics_unchanged(features, targets):
    projector = _populated_projector()
    snapshot = _snapshot(projector)

    with pytest.raises(ValueError):
        projector.retract(features, targets)

    _assert_snapshot(projector, snapshot)


def test_retraction_cannot_remove_more_rows_than_token_support():
    projector = _populated_projector()
    snapshot = _snapshot(projector)
    too_many = torch.tensor([[0.2, 0.1, 0.0], [0.0, 0.2, 0.1],
                             [0.1, 0.0, 0.2]], dtype=torch.float32)

    with pytest.raises(ValueError):
        projector.retract(too_many, [17, 17, 17])

    _assert_snapshot(projector, snapshot)


def test_zero_token_support_is_allowed_but_commit_waits_for_new_support():
    projector = _populated_projector()
    loop = SimpleNamespace(token_ids=list(IDS),
                           w_projector=torch.full((3, len(IDS)), 5.0))
    original_weights = loop.w_projector.clone()
    projector.retract(torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]]), [17, 17])
    assert projector.counts[projector.ids.index(17)] == 0

    with pytest.raises(ValueError, match="support"):
        projector.commit(loop)
    assert torch.equal(loop.w_projector, original_weights)

    _observe(projector, torch.tensor([[0.25, 0.5, 0.75]]), [17])
    projector.commit(loop)
    assert not torch.equal(loop.w_projector, original_weights)

"""Contract tests for the isolated voice-local adaptation experiment."""

import pytest
import torch

from tools.voice_local_adaptation import LocalAfferentReference


def tensor(values, *, requires_grad=False):
    return torch.tensor(values, dtype=torch.float32).reshape(2, 1, -1).requires_grad_(requires_grad)


def test_observe_keeps_running_mean_without_retaining_input_or_gradients():
    ref = LocalAfferentReference()
    first = tensor([1, 3, 10, 14], requires_grad=True)
    ref.observe(first)
    first.detach().fill_(99)
    second = tensor([3, 5, 14, 18], requires_grad=True)
    ref.observe(second)

    state = ref.state_dict()
    assert state["count"] == 2
    torch.testing.assert_close(state["mean"], tensor([2, 4, 12, 16]))
    assert state["mean"].grad_fn is None
    assert not state["mean"].requires_grad
    assert second.grad is None


def test_observe_is_local_to_each_zone_and_accepts_only_consistent_shapes():
    ref = LocalAfferentReference()
    ref.observe(tensor([1, 3, 100, 300]))
    ref.observe(tensor([3, 5, 300, 500]))
    torch.testing.assert_close(ref.state_dict()["mean"], tensor([2, 4, 200, 400]))

    with pytest.raises(ValueError):
        ref.observe(torch.zeros(2, 2, 2))
    with pytest.raises(ValueError):
        ref.observe(torch.zeros(3, 1, 2))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_observation_and_transform_are_rejected(bad):
    ref = LocalAfferentReference()
    with pytest.raises(ValueError):
        ref.observe(torch.full((2, 1, 3), bad))
    ref.observe(torch.zeros(2, 1, 3))
    with pytest.raises(ValueError):
        ref.transform(torch.full((2, 1, 3), bad))


def test_transform_fallbacks_and_zero_input_preserve_zero():
    empty = LocalAfferentReference()
    x = tensor([1, 2, 3, 4])
    y = empty.transform(x)
    assert y is not x
    torch.testing.assert_close(y, x)

    ref = LocalAfferentReference()
    ref.observe(x)
    identical = ref.transform(x.clone())
    torch.testing.assert_close(identical, x)
    zero = torch.zeros_like(x)
    torch.testing.assert_close(ref.transform(zero), zero)


def test_transform_falls_back_per_zone_when_only_one_zone_matches_mean():
    ref = LocalAfferentReference()
    ref.observe(tensor([3, 4, 6, 8]))
    x = tensor([3, 4, 3, 4])
    result = ref.transform(x)
    # Matching zone keeps its original direction; the other follows x - mean.
    torch.testing.assert_close(result, tensor([3, 4, -3, -4]))


def test_transform_uses_residual_direction_and_preserves_each_zone_norm():
    ref = LocalAfferentReference()
    ref.observe(tensor([0, 0, 5, 5]))
    x = tensor([3, 4, 5, 9])
    x_before = x.clone()
    result = ref.transform(x)

    # Zone 0 residual is [3, 4]; zone 1 residual is [0, 4].
    expected = tensor([3, 4, 0, 106**0.5])
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(result.norm(dim=-1), x.norm(dim=-1))
    torch.testing.assert_close(x, x_before)
    assert ref.state_dict()["count"] == 1


def test_transform_is_read_only_and_observations_take_effect_only_after_write():
    ref = LocalAfferentReference()
    probe = tensor([3, 4, 8, 10])
    before = ref.transform(probe)
    ref.observe(tensor([3, 0, 0, 0]))
    after = ref.transform(probe)

    torch.testing.assert_close(before, probe)
    torch.testing.assert_close(after, tensor([0, 5, 8, 10]))
    count = ref.state_dict()["count"]
    mean = ref.state_dict()["mean"].clone()
    ref.transform(probe)
    assert ref.state_dict()["count"] == count
    torch.testing.assert_close(ref.state_dict()["mean"], mean)


def test_state_restore_round_trip_copies_and_validates_state():
    ref = LocalAfferentReference()
    ref.observe(tensor([1, 2, 3, 4]))
    ref.observe(tensor([3, 4, 5, 6]))
    saved = ref.state_dict()
    restored = LocalAfferentReference.restore(saved)
    saved["mean"].fill_(77)
    torch.testing.assert_close(restored.state_dict()["mean"], tensor([2, 3, 4, 5]))
    assert restored.state_dict()["count"] == 2

    empty = LocalAfferentReference.restore({"count": 0, "mean": None})
    assert empty.state_dict() == {"count": 0, "mean": None}
    for invalid in (
        {"count": -1, "mean": None},
        {"count": 1, "mean": None},
        {"count": 0, "mean": torch.zeros(2, 1, 3)},
        {"count": 1, "mean": torch.full((2, 1, 3), float("nan"))},
    ):
        with pytest.raises(ValueError):
            LocalAfferentReference.restore(invalid)


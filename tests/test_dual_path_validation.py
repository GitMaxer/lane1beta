import pytest
import torch

from ziwago.organism.dual_path_validation import Checkpoint, compare_trajectories


def trajectory(values, work=10):
    return [Checkpoint(i, {"v": torch.tensor([v])}, i * work)
            for i, v in enumerate(values)]


def test_matching_work():
    r = compare_trajectories(trajectory([1, 2, 3]), trajectory([1, 2, 3], 5))
    assert r["sampled_states_match"]
    assert r["work_reduction_fraction"] == .5
    assert not r["release_permitted"]


def test_transient_divergence():
    r = compare_trajectories(trajectory([1, 2, 3]), trajectory([1, 9, 3]))
    assert r["first_divergence"]["tick"] == 1
    assert r["last_matching_tick"] == 0
    assert r["work_reduction_fraction"] is None


def test_initial_divergence():
    assert compare_trajectories(trajectory([1, 2]), trajectory([2, 2]))["first_divergence"]["tick"] == 0


def test_length_mismatch():
    assert compare_trajectories(trajectory([1, 2]), trajectory([1]))["first_divergence"]["kind"] == "length_mismatch"


def test_tick_mismatch():
    assert compare_trajectories([Checkpoint(0, 1)], [Checkpoint(1, 1)])["first_divergence"]["kind"] == "tick_mismatch"


@pytest.mark.parametrize("values", [[], [1]])
def test_insufficient(values):
    assert not compare_trajectories(trajectory(values), trajectory(values))["sampled_states_match"]


@pytest.mark.parametrize("points", [
    [Checkpoint(0, 1), Checkpoint(0, 2)],
    [Checkpoint(0, 1, 1)],
    [Checkpoint(0, 1), Checkpoint(1, 2, -1)],
    [Checkpoint(True, 1)],
])
def test_invalid(points):
    with pytest.raises(ValueError):
        compare_trajectories(points, points)

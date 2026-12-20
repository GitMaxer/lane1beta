import itertools

import pytest
import torch

from tools.voice_address_bounds import minimum_gap


def _brute_force(mass, kernel, fixed, winner):
    best = None
    best_perm = None
    best_competitor = None
    for perm in itertools.permutations(range(mass.numel())):
        scores = fixed + mass[list(perm)] @ kernel
        for competitor in range(fixed.numel()):
            if competitor == winner:
                continue
            gap = float((scores[winner] - scores[competitor]).item())
            if best is None or gap < best:
                best, best_perm, best_competitor = gap, perm, competitor
    return best, best_competitor, torch.tensor(best_perm, dtype=torch.long)


def test_minimum_gap_matches_brute_force_on_small_problem():
    mass = torch.tensor([0.0, 1.5, 2.0])
    kernel = torch.tensor([[1.0, -0.5, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 3.0]])
    fixed = torch.tensor([0.25, 0.0, -0.5])

    actual = minimum_gap(mass, kernel, fixed, winner=1)
    expected = _brute_force(mass, kernel, fixed, winner=1)

    assert actual[0] == pytest.approx(expected[0])
    assert actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])


def test_permutation_can_change_the_winner_and_gap_sign():
    mass = torch.tensor([2.0, 0.0])
    kernel = torch.tensor([[2.0, 0.0], [0.0, 2.0]])

    gap, competitor, perm = minimum_gap(mass, kernel, torch.zeros(2), winner=0)

    assert gap == pytest.approx(-4.0)
    assert competitor == 1
    assert torch.equal(perm, torch.tensor([1, 0], dtype=torch.long))


def test_permutation_cannot_change_winner_when_rows_are_identical():
    mass = torch.tensor([2.0, 0.0])
    kernel = torch.tensor([[2.0, 0.0], [2.0, 0.0]])

    gap, competitor, perm = minimum_gap(mass, kernel, torch.zeros(2), winner=0)

    assert gap == pytest.approx(4.0)
    assert competitor == 1
    assert sorted(perm.tolist()) == [0, 1]


def test_zero_values_and_ties_return_a_valid_minimizer():
    mass = torch.zeros(3)
    kernel = torch.zeros(3, 3)
    fixed = torch.zeros(3)

    gap, competitor, perm = minimum_gap(mass, kernel, fixed, winner=2)

    assert gap == 0.0
    assert competitor in (0, 1)
    assert perm.dtype == torch.long
    assert sorted(perm.tolist()) == [0, 1, 2]


@pytest.mark.parametrize(
    "mass,kernel,fixed",
    [
        (torch.ones(1, 2), torch.ones(2, 2), torch.ones(2)),
        (torch.ones(2), torch.ones(2), torch.ones(2)),
        (torch.ones(2), torch.ones(3, 2), torch.ones(2)),
        (torch.ones(2), torch.ones(2, 3), torch.ones(2)),
        (torch.ones(2), torch.ones(2, 3), torch.ones(3, 1)),
        (torch.empty(0), torch.empty(0, 2), torch.ones(2)),
        (torch.ones(2), torch.ones(2, 0), torch.empty(0)),
    ],
)
def test_rejects_bad_shapes(mass, kernel, fixed):
    with pytest.raises(ValueError):
        minimum_gap(mass, kernel, fixed, winner=0)


@pytest.mark.parametrize("winner", [-1, 2, 1.0, True])
def test_rejects_invalid_winner(winner):
    with pytest.raises(ValueError):
        minimum_gap(torch.ones(2), torch.ones(2, 2), torch.ones(2), winner)


@pytest.mark.parametrize("which", ["mass", "kernel", "fixed"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_rejects_nonfinite_values(which, bad_value):
    mass = torch.ones(2)
    kernel = torch.ones(2, 2)
    fixed = torch.ones(2)
    {"mass": mass, "kernel": kernel, "fixed": fixed}[which].view(-1)[0] = bad_value

    with pytest.raises(ValueError):
        minimum_gap(mass, kernel, fixed, winner=0)


def test_rejects_negative_mass():
    with pytest.raises(ValueError):
        minimum_gap(torch.tensor([1.0, -0.1]), torch.ones(2, 2), torch.zeros(2), winner=0)

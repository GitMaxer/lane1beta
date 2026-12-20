"""Small deterministic contracts for the voice population probe helpers."""

import pytest
import torch

from tools.probe_voice_population import firing_summary, rotate_layers
from tools.probe_voice_common_drive import project


def test_rotate_layers_preserves_shape_layers_sum_source_and_rng():
    x = torch.arange(24, dtype=torch.float32).reshape(2, 12)
    before = x.clone()
    layers = {"a": slice(0, 4), "b": slice(4, 9), "c": slice(9, 12)}
    rng_before = torch.random.get_rng_state().clone()

    rotated = rotate_layers(x, layers)

    assert rotated.shape == x.shape
    assert torch.equal(x, before)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert torch.equal(rotated[:, layers["a"]], torch.roll(x[:, layers["a"]], 2, dims=-1))
    assert torch.equal(rotated[:, layers["b"]], torch.roll(x[:, layers["b"]], 2, dims=-1))
    assert torch.equal(rotated[:, layers["c"]], torch.roll(x[:, layers["c"]], 1, dims=-1))
    assert torch.equal(rotated.sum(dim=-1), x.sum(dim=-1))


def _tick(*, ff, tree, bg, noise, basal, margin, spikes, down):
    return {
        "ff": torch.tensor(ff, dtype=torch.float32),
        "tree": torch.tensor(tree, dtype=torch.float32),
        "bg": torch.tensor(bg, dtype=torch.float32),
        "noise": torch.tensor(noise, dtype=torch.float32),
        "basal": torch.tensor(basal, dtype=torch.float32),
        "margin": torch.tensor(margin, dtype=torch.float32),
        "spikes": torch.tensor(spikes, dtype=torch.bool),
        "down": torch.tensor(down, dtype=torch.bool),
    }


def test_firing_summary_uses_cumulative_strictly_greater_ranks_and_keeps_simultaneous_spikes():
    history = [
        _tick(
            ff=[1, 2, 2], tree=[0, 0, 0], bg=[0, 0, 0],
            noise=[0, 0, 0], basal=[1, 2, 2], margin=[-0.1, 0.2, 0.3],
            spikes=[False, True, True], down=[False, False, False],
        ),
        _tick(
            ff=[4, 0, 1], tree=[0, 0, 0], bg=[0, 0, 0],
            noise=[0, 0, 0], basal=[4, 0, 1], margin=[0.4, -0.2, 0.1],
            spikes=[True, False, True], down=[False, False, False],
        ),
    ]

    rows = firing_summary(history)

    expected = [
        {
            "tick": 0, "cell": 1, "margin": 0.2,
            "ff_rank": 1, "tree_rank": 1, "bg_rank": 1,
            "noise_rank": 1, "basal_rank": 1,
        },
        {
            "tick": 0, "cell": 2, "margin": 0.3,
            "ff_rank": 1, "tree_rank": 1, "bg_rank": 1,
            "noise_rank": 1, "basal_rank": 1,
        },
        {
            "tick": 1, "cell": 0, "margin": 0.4,
            "ff_rank": 1, "tree_rank": 1, "bg_rank": 1,
            "noise_rank": 1, "basal_rank": 1,
        },
        {
            "tick": 1, "cell": 2, "margin": 0.1,
            "ff_rank": 2, "tree_rank": 1, "bg_rank": 1,
            "noise_rank": 1, "basal_rank": 2,
        },
    ]
    assert len(rows) == len(expected)
    for row, wanted in zip(rows, expected, strict=True):
        assert {k: row[k] for k in wanted} == pytest.approx(wanted)
    assert [r["ff"] for r in rows] == [2, 2, 5, 3]


def test_firing_summary_zero_inputs_all_tie_at_rank_one():
    history = [
        _tick(
            ff=[0, 0], tree=[0, 0], bg=[0, 0], noise=[0, 0], basal=[0, 0],
            margin=[0.0, -0.1], spikes=[True, True], down=[False, False],
        )
    ]

    rows = firing_summary(history)

    assert [row["cell"] for row in rows] == [0, 1]
    assert all(row[key] == 1 for row in rows for key in (
        "ff_rank", "tree_rank", "bg_rank", "noise_rank", "basal_rank"
    ))
    assert [row["margin"] for row in rows] == pytest.approx([0.0, -0.1])


def test_common_drive_interventions_match_norm_per_sample_without_creating_inputs():
    x = torch.tensor([[3.,4.], [3.,-4.], [0.,0.]])
    center = torch.tensor([[3.,0.]])
    assert torch.equal(project(x,center,"common"),torch.tensor([[5.,0.],[5.,0.],[0.,0.]]))
    assert torch.equal(project(x,center,"residual"),torch.tensor([[0.,5.],[0.,-5.],[0.,0.]]))
    assert torch.count_nonzero(project(center,center,"residual")) == 0
    with pytest.raises(ValueError):
        project(x, center, "other")

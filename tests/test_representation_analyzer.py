import pytest
import torch

from ziwago.cognition.language.representation_analyzer import analyze_representation_layers


def test_layerwise_collapse_and_read_only():
    a = torch.eye(2, requires_grad=True)
    b = a.flip(0)
    before = a.detach().clone()
    zeros = torch.zeros_like(a)
    report = analyze_representation_layers({
        "input": (a, b), "collapsed": (zeros, zeros),
    })
    assert report["layers"]["input"]["exact_collisions"] == 0
    assert report["layers"]["input"]["effective_rank"] == pytest.approx(1)
    assert report["layers"]["collapsed"]["exact_collisions"] == 2
    assert report["layers"]["collapsed"]["effective_rank"] == 0
    assert torch.equal(a, before)
    assert a.grad is None
    assert not report["release_permitted"]


def test_scale_invariance_and_budget():
    a = torch.tensor([[1., 0.], [0., 1.]])
    b = -a
    report = analyze_representation_layers({
        "a": (a, b), "scaled": (a * 1e20, b * 1e20),
    }, max_rank_elements=1)
    for layer in report["layers"].values():
        assert layer["relative_distances"] == pytest.approx([1., 1.])
        assert layer["effective_rank"] is None
        assert layer["rank_status"] == "budget_skipped"


def test_full_rank():
    a = torch.eye(3)
    report = analyze_representation_layers({"x": (a, -a)})
    assert report["layers"]["x"]["effective_rank"] == pytest.approx(3)


def test_invalid_features():
    a = torch.ones(2, 3)
    with pytest.raises(ValueError):
        analyze_representation_layers({"x": (a, a), "y": (a[:1], a[:1])})
    with pytest.raises(ValueError):
        analyze_representation_layers({"x": (a, a * float("nan"))})


def test_mixed_scale_pairs_keep_local_geometry():
    a = torch.tensor([[1e300, 0.], [1e-200, 0.]], dtype=torch.float64)
    b = torch.tensor([[1e300, 0.], [-1e-200, 0.]], dtype=torch.float64)
    report = analyze_representation_layers({"x": (a, b)})["layers"]["x"]
    assert report["exact_collisions"] == report["near_collisions"] == 1
    assert report["relative_distances"] == [0., 1.]
    assert report["effective_rank"] == pytest.approx(1.)


def test_relative_norm_does_not_square_underflow():
    a = torch.tensor([[1., 1e-200]], dtype=torch.float64)
    b = torch.tensor([[1., 0.]], dtype=torch.float64)
    result = analyze_representation_layers({"x": (a,b)}, relative_tolerance=0.)["layers"]["x"]
    assert result["exact_collisions"] == result["near_collisions"] == 0
    assert result["relative_distances"][0] > 0.

import pytest
import torch

from ziwago.organism.state_diagnostics import compare_runtime_snapshots


def test_nested_tensor_divergence():
    a = {"cortex": {"weights": torch.tensor([0., 1.])}, "tick": 7}
    b = {"cortex": {"weights": torch.tensor([-0., 1.])}, "tick": 7}
    report = compare_runtime_snapshots(a, b)
    assert not report["equal_under_handoff_digest"]
    assert report["differences"] == [
        {"path": ("cortex", "weights"), "kind": "tensor_bytes"}
    ]
    assert not report["release_permitted"]


def test_equal_logical_layout():
    a = torch.arange(12).reshape(3, 4).T
    report = compare_runtime_snapshots({"x": a}, {"x": a.contiguous()})
    assert report["equal_under_handoff_digest"]
    assert report["differences"] == []


def test_typed_keys():
    report = compare_runtime_snapshots({True: 5}, {1: 5})
    assert {d["kind"] for d in report["differences"]} == {"added", "removed"}


def test_limit_and_exact_limit():
    assert compare_runtime_snapshots([1, 2], [3, 4], max_differences=1)["truncated"]
    report = compare_runtime_snapshots([1, 2], [3, 2], max_differences=1)
    assert not report["truncated"]
    assert len(report["differences"]) == 1
    with pytest.raises(ValueError):
        compare_runtime_snapshots([], [], max_differences=0)


def test_tensor_metadata():
    assert compare_runtime_snapshots(torch.zeros(2), torch.zeros(3))["differences"][0]["kind"] == "tensor_shape"
    assert compare_runtime_snapshots(torch.zeros(2), torch.zeros(2, dtype=torch.float64))["differences"][0]["kind"] == "tensor_dtype"

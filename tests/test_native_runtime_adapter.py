from types import SimpleNamespace

import pytest
import torch

from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.organism.dual_path_validation import compare_trajectories
from ziwago.organism.trainer_handoff import HandoffError


class Core:
    def __init__(self):
        self.chemistry = SimpleNamespace(tick=0)
        self.spiking_language_loop = torch.nn.Module()
        self.value = torch.tensor([1.])
        self.advance_on_export = False

    def export_runtime_state(self, reuse_tensors=False, versions=None):
        assert reuse_tensors
        versions[id(self.value)] = (self.value, self.value._version)
        if self.advance_on_export:
            self.chemistry.tick += 1
        return {"runtime_version": 19, "value": self.value}


def test_receipt_is_independent_of_later_tensor_mutation():
    core = Core()
    first = capture_native_checkpoint(core)
    digest = first.state["runtime_sha256"]
    core.value.add_(1)
    assert first.state["runtime_sha256"] == digest
    assert capture_native_checkpoint(core).state["runtime_sha256"] != digest


def test_native_pair():
    a, b = Core(), Core()
    left, right = [capture_native_checkpoint(a)], [capture_native_checkpoint(b)]
    a.chemistry.tick = b.chemistry.tick = 1
    left.append(capture_native_checkpoint(a, work=2))
    right.append(capture_native_checkpoint(b, work=1))
    assert compare_trajectories(left, right)["sampled_states_match"]


def test_clock_change_rejected():
    core = Core()
    core.advance_on_export = True
    with pytest.raises(HandoffError):
        capture_native_checkpoint(core)


def test_evaluation_rejected():
    core = Core()
    core._evaluation_depth = 1
    with pytest.raises(HandoffError):
        capture_native_checkpoint(core)


@pytest.mark.parametrize("work", [-1, True, 1.5])
def test_invalid_work(work):
    with pytest.raises(ValueError):
        capture_native_checkpoint(Core(), work=work)

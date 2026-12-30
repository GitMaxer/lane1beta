"""Contract checks for the waking policy. Behavioral results require a real Flat run."""
import argparse
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tools.probes.cycles import run
from tools.probes.cycles.adaptive import SCHEDULE
from tools.probes.cycles.memory import TraceBank
from tools.probes.cycles.waking import TEN, THREE, decide, verdict
from tools.probes.swr.transfer import margins
from ziwago.organism.trainer_handoff import data_sha256


@pytest.mark.parametrize("order,schema", [("CAB", THREE), (SCHEDULE, TEN)])
def test_both_curricula_enable_protection_and_pin_the_policy(order, schema):
    parser = argparse.ArgumentParser()
    run.add_wake_options(parser)
    parser.set_defaults(seed=1877, order=order)

    def header(*argv):
        return run.run_header(parser.parse_args(argv), {}, [], {})

    assert header()["schema"] == schema
    assert header() == header("--day")
    assert header("--compare-wake")["compare_wake"] is True
    assert len({header("--wake-policy", k)["schema"] for k in ("off", "early-stop", "adaptive")}) == 3


def test_a_missed_new_target_vetoes_rehearsal_even_when_an_old_trace_exists():
    old, now = {"a": [1., 1.]}, {"a": [-1., 1.]}
    assert decide(old, now, [], [1, 2], [1])["skip"] == "missing_target"
    assert decide(old, old, [], [1, 2], [1, 2])["skip"] == "no_signal"
    assert decide({}, {}, ["b"], [1, 2], [1, 2])["skip"] is None
    d = decide(old, now, ["b"], [1, 2], [1, 2])
    assert d["degraded"] == ["a"] and d["skip"] is None


def test_no_credit_for_partial_repair_or_an_abstaining_preview():
    fit = dict(skip=None, checks=[dict(source="last", key="a", installed=v, before=-1.)
                                  for v in (1., 0.)])
    assert verdict(fit, ["a"], []) == "no_repair"
    fit["checks"][1]["installed"] = 1.
    assert verdict(fit, ["a"], []) is None
    fit["skip"] = "no_certified_step"
    assert verdict(fit, ["a"], []) == "no_certified_step"


def fixture():
    from test_wake_stability import make_loop

    loop = make_loop()
    loop.w_projector.zero_()
    loop.w_projector[:3, :3] = torch.eye(3)
    x = torch.eye(3, loop.d_features)
    memory = TraceBank()
    memory.items = {"a": [(1, x[[0, 2]], (0, 2))], "b": [(2, x[[1, 2]], (1, 2))]}
    loop.w_projector[0, 1] = 1.1
    core = SimpleNamespace(chemistry=SimpleNamespace(is_awake=True), eos_token_id=2,
                           life=SimpleNamespace(learning_enabled=True), learning_enabled=True,
                           spiking_language_loop=loop)
    runtime = SimpleNamespace(evaluation_depth=0, core_organism=core)
    return runtime, memory, loop


def apply(runtime, memory, *, silent=False, stop=False):
    captured = []
    observed = {} if silent else {"b": True}
    acquired = {"b": dict(decision_ids=[] if silent else [2] if stop else [1, 2])}

    def owner(r):
        return dict(projector=data_sha256(r.core_organism.spiking_language_loop.w_projector),
                    tick=2, outer="same")

    with patch.object(run, "owner", owner):
        run.protect_lesson(runtime, memory, [SimpleNamespace(key="b", target=1)], acquired, observed,
                           {"a": [1., 1.]}, {"a": [-.1, 1.]},
                           lambda stage, **kw: captured.append(kw))
    day, = captured
    return day


@pytest.mark.parametrize("stop", [False, True])
def test_one_live_update_for_interference_even_with_a_simultaneous_early_stop(stop):
    runtime, memory, loop = fixture()
    before = loop.w_projector
    saved = before.clone()
    pin = memory.snapshot()[1]
    day = apply(runtime, memory, stop=stop)
    assert not day["skip"] and day["signal"]["degraded"] == ["a"]
    assert day["fit"]["proposal"]["replay"] == []
    assert day["fit"]["proposal"]["mass"] == pytest.approx(4.)
    assert day["end"]["projector"] == day["fit"]["after"] != day["before"]["projector"]
    assert loop.w_projector is before and torch.equal(before[:, 3:], saved[:, 3:])
    assert (margins(before, memory.snapshot()[0][-1]) > 0).all()
    assert memory.snapshot()[1] == pin


def test_incomplete_coverage_and_rejected_previews_leave_live_weights_unchanged():
    runtime, memory, loop = fixture()
    original = loop.w_projector.clone()
    assert apply(runtime, memory, silent=True)["skip"] == "missing_target"
    with patch.object(run, "verdict", return_value="no_repair"):
        rejected = apply(runtime, memory)
        assert rejected["fit"]["movement"] > 0 and rejected["before"] == rejected["end"]
    assert torch.equal(loop.w_projector, original)


@pytest.mark.parametrize("field", ["evaluation", "sleep", "disabled"])
def test_waking_protection_requires_live_awake_learning(field):
    runtime, memory, loop = fixture()
    runtime.evaluation_depth = int(field == "evaluation")
    runtime.core_organism.chemistry.is_awake = field != "sleep"
    runtime.core_organism.life.learning_enabled = field != "disabled"
    before = loop.w_projector.clone()
    with pytest.raises(RuntimeError, match="active waking"):
        apply(runtime, memory)
    assert torch.equal(loop.w_projector, before)


def test_control_restores_the_carried_owner_after_failure():
    class Fork:
        entry = {}

        def __init__(self, runtime):
            self.tick = runtime.tick
            self.owner = runtime

        def restore(self):
            self.owner.tick = self.tick

    runtime = SimpleNamespace(tick=10, core_organism=None)
    other = Fork(runtime)
    runtime.tick = 20
    with patch.object(run, "Snapshot", Fork), patch.object(run, "wait_for_sleep", return_value=[2]):
        with pytest.raises(RuntimeError, match="physiology"):
            run.contrast_waking(runtime, other, [1], [], [], None)
    assert runtime.tick == 20

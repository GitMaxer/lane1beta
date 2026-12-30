"""Small counterexamples for selective retirement of old decoder inputs."""
from types import SimpleNamespace

import pytest
import torch

from tools.probes.cycles.adaptive import SCHEDULE, alternatives, choose, margins
from tools.probes.cycles.memory import TraceBank, four_lessons, propose, revised, shared_context


def test_ten_lessons_leave_the_earliest_family_out_and_end_with_novel_targets():
    questions = four_lessons(SimpleNamespace(encode_text=lambda text: [text]))
    assert len(SCHEDULE) == 10 and SCHEDULE.count("A") == SCHEDULE.count("D") == 1
    assert SCHEDULE[0] == "A" and SCHEDULE[-1] == "D"
    train = [q for q in questions if q.split == "train"]
    variations = [q for f in "ABCD" for q in shared_context(train[:4], [x for x in train if x.family == f])]
    assert len({q.prompt for q in questions+variations}) == 48
    assert len({q.target for q in train}) == 8


def test_an_old_success_cannot_hide_a_lost_stop():
    fit = {"checks": [
        {"source": "first", "key": "x", "position": 0, "installed": 1.},
        {"source": "last", "key": "x", "position": 0, "installed": .8},
        {"source": "last", "key": "x", "position": 1, "installed": -.3}]}
    assert margins(fit) == {"x": -.3}
    fit["checks"].pop()
    with pytest.raises(ValueError):
        margins(fit)


def test_selective_retirement_requires_improvement_and_preserves_every_other_pair():
    full = {"a": -.15, "b": .05, "c": .9}
    options = alternatives({"a": 3, "b": 2, "c": 2}, full, {"a": .72, "b": .01, "c": 1.})
    assert options == {"history": {}, "trim": {"a": 1}, "refresh": {"a": 2}}
    readings = dict(history=full, trim=dict(full, a=.7), refresh=dict(full, a=1.))
    assert choose(options, readings)[0] == "trim"
    readings["trim"]["b"] = 0.
    assert choose(options, readings)[0] == "refresh"
    readings["refresh"]["a"] = -.01
    assert choose(options, readings)[0] == "history"
    with pytest.raises(ValueError):
        alternatives({"a": 1}, {"a": .01}, {"a": float("nan")})


def test_retirement_cannot_delete_a_key_or_mutate_source():
    memory = TraceBank()
    memory.items = {"a": [(i, torch.eye(2)*i, (0, 1)) for i in [1, 2, 3]]}
    for bad in ({"new": 1}, {"a": 3}, {"a": -1}, {"a": True}):
        with pytest.raises(ValueError):
            revised(memory, bad)
    edited = revised(memory, {"a": 1})
    assert edited.snapshot()[1]["ticks"] == {"a": [2, 3]}
    assert memory.snapshot()[1]["ticks"] == {"a": [1, 2, 3]}


def test_shadow_comparison_never_writes_to_live_owner():
    from test_wake_stability import history, make_loop

    loop = make_loop()
    memory = TraceBank()
    banks = history(loop)
    memory.items = {k: [(i, *b[k]) for i, b in enumerate(banks)] for k in banks[-1]}
    before = loop.w_projector.clone()
    pin = memory.snapshot()[1]
    result = propose(loop, memory, ["a"])
    assert torch.equal(loop.w_projector, before)
    assert memory.snapshot()[1] == pin
    assert result["fits"]["history"]["proposal"]["mass"] == pytest.approx(5.)
    assert result["fits"]["recent"]["proposal"]["mass"] == pytest.approx(5.)


def test_snapshot_is_restricted_to_the_same_run_and_checks_digest(tmp_path):
    import json
    from unittest.mock import patch
    from tools.probes.cycles.restart import read_night, save_night

    header = dict(order=SCHEDULE, seed=1877, owner={"tick": 0}, source={"sha": "abc"})
    prefix = "\n".join(map(json.dumps, [dict(stage="start", **header),
                          dict(stage="lesson", family="A"), dict(stage="carry", seconds=42)]))+"\n"
    snap = SimpleNamespace(core={"x": torch.eye(2)}, outer={})
    path = tmp_path / "night-01.snapshot"
    with patch("tools.probes.cycles.restart.Snapshot", return_value=snap):
        save_night(tmp_path, 1, None, TraceBank(), {}, prefix)
        with pytest.raises(FileExistsError):
            save_night(tmp_path, 1, None, TraceBank(), {}, prefix)
    data, carry = read_night(path, header)
    assert carry["seconds"] == 42 and torch.equal(data["core"]["x"], torch.eye(2))
    with pytest.raises(ValueError, match="requested run"):
        read_night(path, dict(header, seed=42))
    archive = torch.load(path, weights_only=True)
    archive["payload"]["core"]["x"].zero_()
    torch.save(archive, tmp_path / "altered.snapshot")
    with pytest.raises(ValueError, match="invalid run state"):
        read_night(tmp_path / "altered.snapshot", header)


def test_reacquisition_does_not_count_as_uninterrupted_retention():
    from tools.probes.cycles.audit import follow_recoveries

    cycles = [
        dict(lost_before_sleep=["a", "b", "c"], adaptive=["a", "b", "new"], pre=[]),
        dict(lost_before_sleep=["b"], adaptive=["b"], pre=["a"]),
        dict(lost_before_sleep=["a"], adaptive=["a", "b"], pre=["b"]),
    ]
    follow_recoveries(cycles, ["a", "b", "c", "new"])
    assert cycles[0]["restored"] == ["a", "b"]
    assert cycles[0]["next_pre"] == ["a"]
    assert cycles[0]["unbroken_wakes_and_delay"] == ["b"]
    assert cycles[2]["next_pre"] is None
    assert cycles[2]["unbroken_wakes_and_delay"] == ["a"]


def test_review_signal_uses_both_positions_and_rejects_missing_pairs():
    from tools.probes.cycles.review import interference

    before = {"a": [1., 1.], "b": [1., 1.], "c": [-1., 1.], "d": [1., 1.]}
    after = {"a": [1., 0.], "b": [-1., 1.], "c": [-2., 1.], "d": [.1, .1]}
    assert interference(before, after) == ["a", "b"]
    for bad in (dict(after, d=[0.]), dict(after, e=[1., 2.]), dict(after, a=[float("nan"), 1.])):
        with pytest.raises(ValueError):
            interference(before, bad)


def test_drift_excludes_unavailable_pairs_and_the_active_lesson():
    from tools.probes.cycles.audit import check_drift

    history = {
        "a": dict(family="A", exact_eos=True, full_rank=[
            dict(margin=1., feature_sha256=f) for f in ("word", "stop")
        ]),
        "b": dict(family="B", exact_eos=False),
        "c": dict(family="C", exact_eos=True),
    }
    checks = [dict(key="a", position=i, before=1.-i, feature=f)
              for i, f in enumerate(("word", "stop"))]
    decision = dict(fits=dict(history=dict(checks=checks)))
    assert check_drift(history, "C", decision, set()) == dict(
        eligible=["a"], scored=["a"], predicted=["a"], lost=["a"])
    checks[1]["feature"] = "different"
    assert check_drift(history, "C", decision, set()) == dict(
        eligible=["a"], scored=[], predicted=[], lost=[])


def test_old_pair_must_come_from_the_last_wake_and_exclude_heldout():
    from tools.probes.cycles.review import stored_margins

    loop = SimpleNamespace(w_projector=torch.zeros(2, 50257))
    loop.w_projector[0, 7] = 2.
    loop.w_projector[1, 50256] = 1.
    memory = TraceBank()
    questions = [SimpleNamespace(key=k, target=7, split="train") for k in ("old", "new")]
    for q, tick in zip(questions, (10, 20)):
        memory.add([q], {q.key: (torch.eye(2), (7, 50256))}, tick)
    assert stored_margins(loop, memory, questions, 20) == {"new": [2., 1.]}
    questions[0].split = "heldout"
    with pytest.raises(ValueError, match="heldout"):
        stored_margins(loop, memory, questions, 20)

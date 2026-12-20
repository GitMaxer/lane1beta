from copy import deepcopy

import pytest

from ziwago.cognition.language.experience import ActiveExperience


def _experience():
    exp = ActiveExperience(["A", "B"])
    exp.observe("lesson", ("A", "B"), observed=(True, True), committed=True)
    return exp


def _probe(uid, *, mistakes=0, verified=True, flags=None, fragments=None):
    targets = [["A"], ["B"]]
    predictions = ["A", "B"]
    for i in range(mistakes):
        predictions[i] = "wrong"
    if fragments is not None:
        targets = fragments
        predictions = [v for part in fragments for v in part]
    return {
        "uid": uid,
        "pair": ("A", "B"),
        "targets": targets,
        "predictions": predictions,
        "flags": [True, True] if flags is None else flags,
        "verified": verified,
    }


def test_repair_selects_the_largest_verified_error_without_mutating_state():
    exp = _experience()
    before = deepcopy(exp.state_dict())
    result = exp.repair({
        "small": [_probe("p-small", mistakes=1)],
        "largest": [_probe("p-large", mistakes=2)],
    })
    assert result["selected"] == "largest"
    assert result["errors"] == {"small": 1, "largest": 2}
    assert exp.state_dict() == before


def test_repair_does_not_promote_predictions_to_teaching_targets():
    exp = _experience()
    before = exp.stats()
    result = exp.repair({"wrong-answer": [_probe("p1", mistakes=2)]})
    assert result["selected"] == "wrong-answer"
    assert exp.stats() == before
    assert exp.contains("lesson")
    assert not exp.contains("p1")


def test_repair_blocks_unverified_or_fragmentary_probes():
    exp = _experience()
    result = exp.repair({
        "unverified": [_probe("p1", verified=False)],
        "fragmentary": [_probe("p2", flags=[True, False])],
        "valid": [_probe("p3", mistakes=1)],
    })
    assert result["blocked"] == ["unverified", "fragmentary"]
    assert result["errors"] == {"valid": 1}
    assert result["selected"] == "valid"


def test_repair_returns_none_when_usable_probes_have_no_errors():
    result = _experience().repair({"clean": [_probe("p1")]})
    assert result["selected"] is None
    assert result["errors"] == {"clean": 0}


@pytest.mark.parametrize("probes", [
    {"dup": [_probe("same"), _probe("same")]},
    {"first": [_probe("shared")], "second": [_probe("shared")]},
    {"bad": [_probe("lesson")]},  # already committed receipt
    {"unbalanced": [_probe("p1"), {**_probe("p2"), "pair": ("A", "A")}]},
    {"unbalanced": [_probe("p1"), {**_probe("p2"), "targets": [["A", "x"], ["B"]], "predictions": ["A", "x", "B"], "flags": [True, True, True]}]},
])
def test_repair_rejects_duplicate_and_unbalanced_inputs(probes):
    with pytest.raises((TypeError, ValueError)):
        _experience().repair(probes)


def test_repair_requires_equal_decision_budget_across_batches():
    extra_decision = _probe("p2")
    extra_decision["targets"] = [["A", "x"], ["B", "y"]]
    extra_decision["predictions"] = ["A", "x", "B", "y"]
    extra_decision["flags"] = [True] * 4
    with pytest.raises(ValueError):
        _experience().repair({"one": [_probe("p1")], "two": [extra_decision]})

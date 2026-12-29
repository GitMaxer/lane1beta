"""An external switch and three speakers with the same wrong story."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

feed = Flat.observe_counterfactual_stream
answer = Flat.answer_counterfactual
SPEAKERS = ("north", "south", "west")
TEXT = " ".join(f"{head} is {tail}." for head in ("a", "b", "c")
                for tail in [*(f"op{i} p" for i in range(6)), *(["p", "q"]*3)])
TRUE = {20, 21, 22}
RUMOR = {20, 21, 23}


@pytest.fixture
def core():
    vectors = torch.eye(64, dtype=torch.float64)
    vectors[2] = -vectors[1]
    ids = {"p": 1, "q": 2, "is": 4, "a": 11, "b": 12, "c": 13}
    ids.update({f"op{i}": 20+i for i in range(6)})
    return SimpleNamespace(
        learning_enabled=True, online_learning_enabled=True,
        external_online_learning_allowed=True, _evaluation_depth=0,
        vsa_encoder=SimpleNamespace(project_token_to_cortex=lambda i: vectors[i]),
        encode_text=lambda s: [ids[w] for w in s.split()],
        clause_content_ids=lambda seq: [i for i in seq if i != 4],
        decode_token=lambda i: " x", multiscale_basis=vectors[[1, 3]],
        reciprocal_context=vectors[4])


def run(core, *, rumor=RUMOR, real=TRUE, flip=None, missing=False, budget=27, roster=SPEAKERS):
    before = getattr(core, "operator_memory", None)
    feed(core, TEXT[:5])
    row = feed(core, TEXT[5:], final=True, budget=budget, sources=roster)
    step = 0
    while q := row["question"]:
        assert not row["batches"] and getattr(core, "operator_memory", None) is before
        if q["action"] == "report":
            bit = None if rumor is None else 20+q["index"] in rumor
        else:
            assert q["source"] == "environment"
            assert len(q["operators"]) in (2, 3)
            assert len(set(map(tuple, q["operators"]))) == len(q["operators"])
            bit = q["start"]
            for key, in q["operators"]:
                if key not in real:
                    bit = not bit
            step += 1
            if flip == step:
                bit = not bit
            if missing:
                bit = None
        row = answer(core, q, q["source"], bit)
    assert not hasattr(core, "external_operator_stream")
    return row["batches"][0]


def learned(core):
    rows = core.operator_memory["rows"]
    assert len(rows) == 6 and all(n == 3 and abs(w) == 1 for k, n, w in rows)
    return {k[0] for k, _, w in rows if w == 1}


@pytest.mark.parametrize("flip", [None, 1, 2, 3, 4, 5, 6])
def test_shared_lie_and_one_bad_measurement(core, flip):
    b = run(core, flip=flip)
    assert b["stop"] == "verified" and b["reference"] != b["winner"]
    assert b["remaining"] == 1 and len(b["writes"]) == 18
    assert all(r["remaining"] == 20 for r in b["history"][:12])
    assert sorted(i for errors in b["conflicts"].values() for i in errors) == [2, 2, 3, 3]
    assert learned(core) == TRUE
    assert not hasattr(core, "source_trust")


def test_same_words_and_reports_different_environment(core):
    original = run(core)
    del core.operator_memory
    alternative = run(core, real=RUMOR)
    assert original["history"][:12] == alternative["history"][:12]
    assert original["history"][12]["question"] == alternative["history"][12]["question"]
    assert original["winner"] != alternative["winner"]
    assert learned(core) == RUMOR and not any(alternative["conflicts"].values())


def test_initialization_changes_but_truth_does_not_depend_on_testimony(core):
    a = run(core)
    del core.operator_memory
    b = run(core, rumor=TRUE)
    assert a["reference"] != b["reference"] and a["winner"] == b["winner"]
    trials = lambda batch: [e["question"] for e in batch["history"][12:]]
    assert [q["operators"] for q in trials(a)] == [q["operators"] for q in trials(b)]
    assert [q["start"] for q in trials(a)] != [q["start"] for q in trials(b)]
    del core.operator_memory
    c = run(core, roster=(), budget=15)
    assert c["winner"] == a["winner"] and c["conflicts"] == {}
    assert learned(core) == TRUE


@pytest.mark.parametrize("cap", [0, 7, 12, 13, 14])
def test_incomplete_measurements_do_not_write(core, cap):
    b = run(core, budget=cap)
    assert len(b["history"]) == cap and b["stop"] == "budget"
    assert b["deferred"] and not b["writes"] and b["remaining"] > 1
    assert not hasattr(core, "operator_memory")


def test_silence_preserves_previous_table_and_is_not_an_error(core):
    b = run(core, rumor=None)
    assert not any(b["conflicts"].values()) and learned(core) == TRUE
    bank = core.operator_memory
    b = run(core, missing=True)
    assert b["deferred"] and not b["writes"] and len(b["history"]) == 27
    assert b["remaining"] == 20 and not any(b["conflicts"].values())
    assert core.operator_memory is bank


def test_pending_action_is_private_and_channel_bound(core):
    q = feed(core, TEXT, final=True)["question"]
    original = deepcopy(q)
    q["operators"][0][0] = 900
    state = core.external_operator_stream
    for invalid, source in [(q, "environment"), (original, "north"),
                            (dict(original, start=not original["start"]), "environment")]:
        with pytest.raises(ValueError):
            answer(core, invalid, source, False)
    with pytest.raises(TypeError):
        answer(core, original, "environment", 0)
    core._evaluation_depth = 1
    with pytest.raises(RuntimeError):
        answer(core, original, "environment", True)
    core._evaluation_depth = 0
    core.operator_memory = {"version": 1, "rows": []}
    with pytest.raises(RuntimeError, match="changed"):
        answer(core, original, "environment", True)
    assert core.external_operator_stream is state
    del core.operator_memory
    answer(core, original, "environment", None)
    with pytest.raises(ValueError):
        answer(core, original, "environment", True)
    Flat.configure_online_learning(core, enabled=False)
    assert not hasattr(core, "external_operator_stream") and not hasattr(core, "operator_memory")


@pytest.mark.parametrize("kwargs", [
    {"sources": ["a"]}, {"sources": ["a", "a"]}, {"sources": ["a", "environment"]},
    {"environment": ""}, {"budget": True}, {"budget": 71}, {"seed": False}, {"policy": "foo"}])
def test_invalid_sessions(core, kwargs):
    with pytest.raises(ValueError):
        feed(core, TEXT, final=True, **kwargs)
    assert not hasattr(core, "external_operator_stream")


def test_no_cross_policy_or_partial_chunk_commit(core):
    feed(core, "a")
    with pytest.raises(ValueError):
        Flat.observe_dependence_stream(core, " is p.")
    with pytest.raises(KeyError):
        feed(core, " is p. invalid.", final=True)
    assert core.external_operator_stream.partial == "a"
    assert feed(core, " is p.", final=True)["batches"][0]["stop"] == "no_evidence"
    Flat.observe_dependence_stream(core, "a")
    with pytest.raises(ValueError):
        feed(core, " is p.")

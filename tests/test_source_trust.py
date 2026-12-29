"""Source learning must be grounded, reversible and separate from sign votes."""
from types import SimpleNamespace

import pytest
import torch

from ziwago.cognition.language import trust
from ziwago.cortex.moe_cortex import export_runtime_tree, load_runtime_tree
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

feed = Flat.observe_trust_stream
reply = Flat.answer_trust
TIED = " ".join(f"{head} is {tail}." for head in ("a", "b", "c")
                for tail in ("new p", "other p", "q", "p"))
RESOLVED = TIED + " d is q. d is new p."


@pytest.fixture
def core():
    vectors = torch.eye(64, dtype=torch.float64)
    vectors[2] = -vectors[1]
    ids = {"p": 1, "q": 2, "is": 4, "new": 6, "other": 7, "a": 11, "b": 12, "c": 13, "d": 14}
    return SimpleNamespace(
        learning_enabled=True, online_learning_enabled=True,
        external_online_learning_allowed=True, _evaluation_depth=0,
        vsa_encoder=SimpleNamespace(project_token_to_cortex=lambda i: vectors[i]),
        encode_text=lambda s: [ids[w] for w in s.split()],
        clause_content_ids=lambda seq: [i for i in seq if i != 4],
        decode_token=lambda i: " x", multiscale_basis=vectors[[1, 3]],
        reciprocal_context=vectors[4])


def run(core, sources, *, flip=(), skip=(), budget=42):
    row = feed(core, TIED, final=True, sources=sources, budget=budget)
    while q := row["question"]:
        s = q["source"]
        # The plain facts are q and p. The first operator inverts p to q.
        truth = q["action"] != "control"
        answer = None if s in skip else truth != (s in flip)
        row = reply(core, q, s, answer)
    return row["batches"][0]


def test_cross_checks_and_inversion_without_extra_writes(core):
    b = run(core, ["u", "v", "w", "x", "y"], flip={"u"})
    assert b["stop"] == "confirmed" and b["posterior"]["stable"]
    assert b["posterior"]["reliability"]["u"] < .5
    assert b["posterior"]["reliability"]["v"] > .5
    assert any(h["question"]["action"] == "cross_check" for h in b["history"])
    assert trust.profiles(core.source_trust)["u"] == (False, False)
    assert core.operator_memory["rows"] == [[[6], 3, -1.], [[7], 3, 1.]]
    assert len(b["writes"]) == 6 and not hasattr(core, "external_operator_stream")


def test_defer_then_learn_from_verified_history(core):
    first = run(core, ["u", "v", "w"])
    assert first["deferred"] and first["posterior"]["probability"] < .99
    assert not first["writes"] and not hasattr(core, "operator_memory")
    saved = export_runtime_tree(core.source_trust)
    for _ in range(3):
        final = run(core, ["u", "v", "w"])
        if not final["deferred"]:
            break
    assert final["stop"] == "confirmed"
    assert len(final["history"]) < len(first["history"])
    prior = load_runtime_tree(None, saved)
    assert trust.profiles(prior)["u"] == (True, True)
    assert prior != core.source_trust
    previous = core.operator_memory
    b = run(core, ["u", "v"], skip={"u", "v"})
    assert b["deferred"] and previous is core.operator_memory


def test_single_speaker_updates_only_calibration(core):
    b = run(core, ["sole"])
    assert b["stop"] == "one_source" and b["deferred"]
    assert len(b["history"]) == 2 and b["posterior"]["without"] == [.5]
    assert not hasattr(core, "operator_memory")
    assert trust.profiles(core.source_trust) == {"sole": (True, True)}


def test_missing_answers_are_not_negative_votes(core):
    b = run(core, ["u", "v", "w"], skip={"u", "v", "w"})
    assert b["stop"] == "no_informative_question" and len(b["history"]) == 6
    assert not hasattr(core, "source_trust") and not hasattr(core, "operator_memory")


def test_high_joint_probability_does_not_override_source_dependency(core):
    core.source_trust = dict(version=1, rows=[["first", [True]*16]])
    row = feed(core, TIED, final=True, sources=["first", "second"])
    while q := row["question"]:
        row = reply(core, q, q["source"], None if q["source"] == "second" else
                    q["action"] != "control")
    b, = row["batches"]
    assert not b["posterior"]["stable"] and b["deferred"]
    assert b["posterior"]["without"][0] == .5 and not b["writes"]


def test_revalidated_profile_evicts_oldest_and_forgets_old_checks(core):
    core.source_trust = dict(version=1, rows=[[str(i), [True]*16] for i in range(32)])
    run(core, ["0"], flip={"0"})
    run(core, ["new"])
    profiles = trust.profiles(core.source_trust)
    assert len(profiles) == 32 and "1" not in profiles
    assert profiles["0"] == (True,)*15+(False,)
    assert profiles["new"] == (True, True)


def test_no_question_when_text_already_resolves(core):
    b, = feed(core, RESOLVED, final=True, sources=["x"])["batches"]
    assert b["stop"] == "observations" and b["survivors"] == 1
    assert not b["history"] and not hasattr(core, "source_trust")


def test_atomic_chunk_and_question_protocol(core):
    feed(core, "a is new p. a")
    with pytest.raises(KeyError):
        feed(core, " is other p. bad.", final=True, sources=["u"])
    assert core.external_operator_stream.partial == "a"
    q = feed(core, TIED[len("a is new p. a"):], sources=["u", "v"], final=True)["question"]
    pending = core.external_operator_stream
    with pytest.raises(ValueError):
        reply(core, q, "v", False)
    with pytest.raises(ValueError):
        reply(core, dict(q, turn=8), "u", False)
    with pytest.raises(TypeError):
        reply(core, q, "u", 1)
    core._evaluation_depth = 1
    with pytest.raises(RuntimeError, match="disabled"):
        reply(core, q, "u", False)
    core._evaluation_depth = 0
    assert core.external_operator_stream is pending
    core.source_trust = {"version": 1, "rows": []}
    with pytest.raises(RuntimeError, match="changed"):
        reply(core, q, "u", False)
    del core.source_trust
    next_q = reply(core, q, "u", False)["question"]
    assert not hasattr(core, "source_trust") and next_q["turn"] == 2
    with pytest.raises(ValueError):
        reply(core, q, "u", False)
    Flat.configure_online_learning(core, enabled=False)
    assert not hasattr(core, "source_trust") and not hasattr(core, "external_operator_stream")


@pytest.mark.parametrize("method", [Flat.observe_operator_stream, Flat.observe_episodic_stream,
                                    Flat.observe_predictive_stream, Flat.observe_active_stream])
def test_separate_modes(core, method):
    feed(core, "a")
    with pytest.raises(ValueError):
        method(core, " is q.")
    feed(core, " is q.", final=True, sources=["s"])
    method(core, "a")
    with pytest.raises(ValueError):
        feed(core, " is q.")


@pytest.mark.parametrize("sources", [[], "abc", [""], ["a", "a"], [" x"], [1], ["z"]*9])
def test_invalid_sources(core, sources):
    with pytest.raises(ValueError):
        feed(core, "", final=True, sources=sources)


@pytest.mark.parametrize("bad", [
    {"version": True, "rows": []}, {"version": 1, "rows": [["x", [1]]]},
    {"version": 1, "rows": [["x", [False]*17]]}, {"version": 1, "rows": [["x", []]]},
    {"version": 1, "rows": [["x", [False]], ["x", [True]]]},
])
def test_profile_snapshot_guard(core, bad):
    state = {"runtime_version": 19, "core": {"source_trust": bad},
             "moe_cortex": {"state": {}}, "spiking_language_loop": {}}
    with pytest.raises(ValueError, match="source"):
        Flat._validate_runtime_state_snapshot(core, state)
    assert not hasattr(core, "source_trust")

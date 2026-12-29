"""Small ambiguous transcripts exercise the actual Flat entry points."""
from types import SimpleNamespace

import pytest
import torch

from ziwago.cognition.language import clarification as model
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

feed = Flat.observe_active_stream
reply = Flat.answer_clarification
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


@pytest.mark.parametrize("same,sign", [(True, -1), (False, 1)])
def test_question_is_observed_and_answer_is_the_only_intervention(core, same, sign):
    for char in TIED:
        r = feed(core, char)
        assert not r["batches"] and r["question"] is None
    r = feed(core, "", final=True)
    q = r["question"]
    assert q["text"] == "Do “a is new p” and “a is q” describe the same outcome?"
    assert (q["yes"], q["no"], q["bits"], q["choices"]) == (1, 1, 1., 1)
    assert not r["batches"] and not hasattr(core, "operator_memory")
    out = reply(core, q, same)
    b, = out["batches"]
    assert out["question"] is None and b["stop"] == "resolved"
    assert b["initial"] == 2 and b["survivors"] == 1
    assert len(b["writes"]) == 6 and len(b["history"]) == 1
    assert core.operator_memory["rows"] == [[[6], 3, sign], [[7], 3, -sign]]
    assert not hasattr(core, "external_operator_stream")
    with pytest.raises(ValueError, match="outstanding"):
        reply(core, q, same)


def test_refusal_exhausts_equivalent_questions_without_overwriting(core):
    original = feed(core, RESOLVED, final=True)
    assert original["question"] is None and not original["batches"][0]["history"]
    mem = core.operator_memory
    q = feed(core, TIED, final=True)["question"]
    b, = reply(core, q, None)["batches"]
    assert b["stop"] == "no_informative_question" and b["survivors"] == 2
    assert len(b["history"]) == 1 and not b["writes"] and core.operator_memory is mem


def test_abstain_and_budget_are_distinct(core):
    feed(core, TIED, budget=3)
    b, = feed(core, "", final=True, budget=0)["batches"]
    assert not b["history"] and b["stop"] == "budget" and not b["writes"]
    for s, why in [("a is q.", "no_evidence"), (RESOLVED+" a is new p. a is p.", "inconsistent")]:
        result = feed(core, s, final=True)
        assert result["question"] is None
        assert result["batches"][0]["stop"] == why
    assert not hasattr(core, "operator_memory")


@pytest.mark.parametrize("incorrect", [0, 1, 2, 3])
def test_one_error_mode_handles_repeated_binary_test(core, incorrect):
    row = feed(core, TIED, final=True, policy="robust", budget=3)
    while q := row["question"]:
        assert not hasattr(core, "operator_memory")
        row = reply(core, q, q["turn"] != incorrect)
    b, = row["batches"]
    assert b["stop"] == "resolved" and len(b["writes"]) == 6
    assert len(b["history"]) == (3 if incorrect in (1, 2) else 2)
    assert b["history"][0]["remaining"] == 2 and b["history"][0]["one_conflict"] == 1
    assert b["history"][0]["question"]["volume_yes"] == 4
    assert core.operator_memory["rows"] == [[[6], 3, -1], [[7], 3, 1]]


def test_one_error_budget_exhaustion_preserves_both_possible_signs(core):
    q = feed(core, TIED, final=True, policy="robust", budget=1)["question"]
    b, = reply(core, q, True)["batches"]
    assert b["stop"] == "budget" and b["positive"] == [1, 1]
    assert b["survivors"] == 2 and not hasattr(core, "operator_memory")


def test_pair_query_and_decline_use_equivalence_on_current_pool():
    # The first column fixes 1/4 of the mass, the second another 1/4.
    # Comparing them splits the mass exactly in half.
    a = model.Probe(1, 3, False, 1)
    b = model.Probe(2, 3, False, 2)
    c = model.Probe(1, 2, True, 12)
    plan = model.Plan(15, (1, 2), (a, b, c))
    assert model.choose(plan, 15, "gain", 71, 0)[0] == c
    assert model.choose(plan, 15, "direct", 71, 0)[0] == a
    assert model.choose(plan, 15, "gain", 71, 1, (12,))[0] == a
    assert model.choose(plan, 3, "gain", 71, 2, (1,)) is None


def test_pending_is_atomic_under_failure_and_explicit_disable(core):
    q = feed(core, TIED, final=True)["question"]
    initial = core.external_operator_stream
    q["left"] += 1
    with pytest.raises(ValueError, match="Stale"):
        reply(core, q, True)
    q["left"] -= 1
    with pytest.raises(TypeError):
        reply(core, q, 1)
    core._evaluation_depth = 1
    with pytest.raises(RuntimeError, match="disabled"):
        reply(core, q, False)
    core._evaluation_depth = 0
    core.operator_memory = {"version": 1, "rows": []}
    with pytest.raises(RuntimeError, match="changed"):
        reply(core, q, False)
    del core.operator_memory
    assert core.external_operator_stream is initial
    Flat.configure_online_learning(core, enabled=False)
    assert not hasattr(core, "external_operator_stream") and not hasattr(core, "operator_memory")


@pytest.mark.parametrize("other", [Flat.observe_operator_stream, Flat.observe_episodic_stream,
                                   Flat.observe_predictive_stream])
def test_cannot_mix_modes(core, other):
    feed(core, "a")
    with pytest.raises(ValueError):
        other(core, " is q.")
    q = feed(core, TIED[1:], final=True)["question"]
    with pytest.raises(ValueError):
        other(core, "a")
    with pytest.raises(ValueError):
        feed(core, "a")
    reply(core, q, True)
    other(core, "a")
    with pytest.raises(ValueError):
        feed(core, " is q.")


@pytest.mark.parametrize("kw", [dict(seed=True), dict(budget=-1), dict(budget=15),
                                dict(policy="robust", budget=43), dict(policy="gold")])
def test_invalid_config(core, kw):
    with pytest.raises(ValueError):
        feed(core, TIED, final=True, **kw)
    assert not hasattr(core, "external_operator_stream")


def test_malformed_chunk_rolls_back_text_and_observations(core):
    feed(core, "a is new p. a")
    with pytest.raises(KeyError):
        feed(core, " is other p. invalid.", final=True)
    assert core.external_operator_stream.texts == {1: "a is new p"}
    assert core.external_operator_stream.partial == "a"
    assert feed(core, TIED[len("a is new p. a"):], final=True)["question"]["turn"] == 1


def test_interactive_reader_validates_human_input(core):
    from tools.probes.ask_active import interact
    responses = iter(("unknown", "ДА"))
    display = []
    core.decode_tokens = lambda ids: {6: "new", 7: "other"}[ids[0]]
    b = interact(core, TIED, "gain", 2, 71, ask=lambda _: next(responses), show=display.append)
    assert b["history"][0]["same"] is True
    assert display[-2:] == ["- new", "+ other"]

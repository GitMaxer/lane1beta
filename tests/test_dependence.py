"""Independence, common-polarity failure, missing observations and atomicity."""
from types import SimpleNamespace

import pytest
import torch

from ziwago.cognition.language import dependence as model
from ziwago.cognition.language.clarification import Probe
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

feed = Flat.observe_dependence_stream
reply = Flat.answer_dependence
NAMES = ("one", "two", "three")
PANEL = " ".join(f"{head} is {tail}." for head in ("a", "b", "c")
                 for tail in [*(f"op{i} p" for i in range(8)), *(["p", "q"]*4)])
SMALL = " ".join(f"{head} is {tail}." for head in ("a", "b", "c")
                 for tail in ("op0 p", "op1 p", "p", "q"))


@pytest.fixture
def core():
    vectors = torch.eye(64, dtype=torch.float64)
    vectors[2] = -vectors[1]
    ids = {"p": 1, "q": 2, "is": 4, "a": 11, "b": 12, "c": 13, "d": 14}
    ids.update({f"op{i}": 20+i for i in range(8)})
    return SimpleNamespace(
        learning_enabled=True, online_learning_enabled=True,
        external_online_learning_allowed=True, _evaluation_depth=0,
        vsa_encoder=SimpleNamespace(project_token_to_cortex=lambda i: vectors[i]),
        encode_text=lambda s: [ids[w] for w in s.split()],
        clause_content_ids=lambda seq: [i for i in seq if i != 4],
        decode_token=lambda i: " x", multiscale_basis=vectors[[1, 3]],
        reciprocal_context=vectors[4])


def panel(core, *, liar=(), witness="meter", skip=(), budget=42, grouped=True, text=PANEL):
    row = feed(core, text, final=True, sources=NAMES, witness=witness, budget=budget,
               grouped=grouped, seed=41)
    before = getattr(core, "operator_memory", None)
    while q := row["question"]:
        assert not row["batches"] and getattr(core, "operator_memory", None) is before
        # The first four operators preserve p, the others reverse it.
        s = q["source"]
        yes = (q["index"] < 4) != (s in liar)
        row = reply(core, q, s, None if s in skip else yes)
    assert not hasattr(core, "external_operator_stream")
    return row["batches"][0]


@pytest.mark.parametrize("liars,edges", [((), 0), (NAMES[:1], 0), (NAMES[:2], 1), (NAMES, 3)])
def test_wrong_agreement_is_distinct_from_correct_agreement(core, liars, edges):
    b = panel(core, liar=liars)
    assert b["stop"] == "confirmed" and b["checks"] == 3
    assert b["initial"] == 70 and b["remaining_after_checks"] > 1
    assert len(b["history"]) == 27 and len(b["writes"]) == 24
    assert sum(e["linked"] for e in b["pairs"]) == edges
    assert [r[2] for r in core.operator_memory["rows"]] == [1.]*4+[-1.]*4
    assert all(r[1] == 3 for r in core.operator_memory["rows"])
    assert not hasattr(core, "source_trust")


def test_same_speaker_bits_without_grounding_are_not_a_certificate(core):
    b = panel(core, liar=NAMES, witness=None)
    assert b["stop"] == "unverified" and b["deferred"] and not b["writes"]
    assert b["checks"] == 0 and not any(e["linked"] for e in b["pairs"])
    assert not hasattr(core, "operator_memory")


def test_wrong_external_bit_channel_has_real_consequences(core):
    b = panel(core, liar=["meter"])
    assert all(p["linked"] for p in b["pairs"])
    assert [r[2] for r in core.operator_memory["rows"]] == [-1.]*4+[1.]*4


def test_refusals_do_not_become_disagreements_or_writes(core):
    panel(core)
    saved = core.operator_memory
    b = panel(core, skip=["meter"])
    assert b["stop"] == "insufficient_checks" and b["checks"] == 0
    assert core.operator_memory is saved and not b["writes"]
    b = panel(core, skip=NAMES)
    assert b["stop"] == "weak_evidence" and core.operator_memory is saved
    assert all(p["common"] == 0 and not p["linked"] for p in b["pairs"])


@pytest.mark.parametrize("cap", [0, 5, 24, 25, 26])
def test_budget_does_not_silently_spend_more_turns(core, cap):
    b = panel(core, budget=cap, liar=NAMES)
    assert len(b["history"]) == cap and b["stop"] == "budget" and b["deferred"]
    assert not hasattr(core, "operator_memory")


def test_one_bit_resolves_two_worlds_but_does_not_establish_a_dependency(core):
    b = panel(core, text=SMALL, liar=NAMES)
    assert b["stop"] == "witness_only" and b["checks"] == 1
    assert not any(e["linked"] for e in b["pairs"])
    assert len(b["writes"]) == 6


def test_observation_only_solution_avoids_unnecessary_questions(core):
    b = panel(core, text=SMALL+" d is op0 p. d is p.")
    assert b["stop"] == "observations" and not b["history"] and len(b["writes"]) == 7


def test_grouping_is_transitive_but_keeps_direct_evidence_separate():
    yes = {i: True for i in range(8)}
    votes = {"x": dict(yes), "y": dict(yes), "z": dict(yes)}
    votes["x"][2] = votes["x"][3] = False
    votes["z"][4] = votes["z"][5] = False
    pairs, groups = model._groups(votes, {0: False, 1: False})
    assert groups == [["x", "y", "z"]]
    assert [e["linked"] for e in pairs] == [True, False, True]
    assert len(model._groups(votes, {0: False})[1]) == 3


def test_duplicate_voices_do_not_multiply_family_odds():
    probes = [Probe(k, 0, False, 1 if k < 2 else 3) for k in range(8)]
    reports = {s: {k: True for k in range(8)} for s in NAMES}
    a = model._rank(probes, reports, [NAMES], 3)
    b = model._rank(probes, reports, [[s] for s in NAMES], 3)
    assert a["scale"] == 3 and a["runner"] == 28**3
    assert b["scale"] == 1 and b["runner"] == 28**3


def test_witness_identity_and_stale_question_are_guarded(core):
    row = feed(core, SMALL, final=True, sources=NAMES, witness="meter")
    old = row["question"]
    while (q := row["question"])["action"] != "observe":
        row = reply(core, q, q["source"], False)
    state = core.external_operator_stream
    for changed, s in [(q, "one"), (old, "one"), (dict(q, index=42), "meter")]:
        with pytest.raises(ValueError):
            reply(core, changed, s, True)
    with pytest.raises(TypeError):
        reply(core, q, "meter", 1)
    core._evaluation_depth = 1
    with pytest.raises(RuntimeError, match="disabled"):
        reply(core, q, "meter", True)
    core._evaluation_depth = 0
    core.operator_memory = {"version": 1, "rows": []}
    with pytest.raises(RuntimeError, match="changed"):
        reply(core, q, "meter", True)
    del core.operator_memory
    assert core.external_operator_stream is state
    Flat.configure_online_learning(core, enabled=False)
    assert not hasattr(core, "external_operator_stream") and not hasattr(core, "operator_memory")


@pytest.mark.parametrize("source,witness", [(["a"], None), (["a", "a"], None),
                                           (NAMES, "two"), (NAMES, ""), (["", "b"], "c")])
def test_source_contract(core, source, witness):
    with pytest.raises(ValueError):
        feed(core, PANEL, final=True, sources=source, witness=witness)


@pytest.mark.parametrize("method", [Flat.observe_operator_stream, Flat.observe_episodic_stream,
                                    Flat.observe_predictive_stream, Flat.observe_active_stream,
                                    Flat.observe_trust_stream])
def test_isolated_input_and_atomic_chunks(core, method):
    feed(core, "a")
    with pytest.raises(ValueError):
        method(core, " is p.")
    with pytest.raises(KeyError):
        feed(core, " is p. invalid.", final=True, sources=NAMES)
    assert core.external_operator_stream.partial == "a"
    feed(core, " is p.", final=True, sources=NAMES)
    method(core, "a")
    with pytest.raises(ValueError):
        feed(core, " is p.")

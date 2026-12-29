"""Small exchangeable worlds exercise the actual Flat learning entry point."""
from types import SimpleNamespace
import random

import pytest
import torch

from ziwago.cognition.language import predictive as model
from ziwago.cognition.language.episodic import Visit
from ziwago.cognition.language.operator_memory import recognize
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat


@pytest.fixture
def core():
    vectors = torch.eye(64, dtype=torch.float64)
    vectors[2] = -vectors[1]
    ids = {"p": 1, "q": 2, "r": 3, "is": 4, ",": 5, "new": 6, "other": 7,
           "zero": 8, "one": 9, "tail": 10, "alpha": 11, "beta": 12,
           "gamma": 13, "delta": 14, "near": 15, "noise": 16}
    return SimpleNamespace(
        learning_enabled=True, online_learning_enabled=True,
        external_online_learning_allowed=True, _evaluation_depth=0,
        vsa_encoder=SimpleNamespace(project_token_to_cortex=lambda i: vectors[i]),
        encode_text=lambda s: [ids[w] for w in s.replace(",", " , ").split()],
        clause_content_ids=lambda seq: [i for i in seq if i not in (4, 5)],
        decode_token=lambda i: "," if i == 5 else " x",
        multiscale_basis=vectors[[1, 3]], reciprocal_context=vectors[4])


feed = Flat.observe_predictive_stream
TIED = [f"{h} is {end}." for h in ("alpha", "beta", "gamma")
        for end in ("new p", "other p", "q", "p")]
RESOLVED = TIED + ["delta is q.", "delta is new p."]


def test_tie_is_reported_without_learning(core):
    out = feed(core, " ".join(TIED), final=True)
    b, = out["batches"]
    assert b["tested"] == 4 and b["survivors"] == 2 and b["positive"] == [1, 1]
    assert b["status"] == "ambiguous" and not b["writes"]
    assert all(not g["sign"] and len(g["candidates"]) == 2 for g in b["predictions"])
    assert not hasattr(core, "operator_memory")


def test_late_constraint_changes_both_predictions_before_consolidation(core):
    r = feed(core, " ".join(TIED))
    assert not r["batches"] and not hasattr(core, "operator_memory")
    r = feed(core, "delta is q. delta is new p.", final=True)
    b, = r["batches"]
    assert [c["remaining"] for c in b["constraints"]] == [2, 2, 2, 1]
    assert core.operator_memory["rows"] == [[[6], 4, -1.], [[7], 3, 1.]]
    assert b["predictions"][0] == dict(claim=1, key=0, sign=-1, candidates=[3])
    assert not hasattr(core, "external_operator_stream")


@pytest.mark.parametrize("seed", [17, 29, 41, 53])
def test_order_chunk_and_inverse_invariance(core, seed):
    units = RESOLVED.copy()
    random.Random(seed).shuffle(units)
    for c in " ".join(units):
        assert not feed(core, c)["batches"]
    r = feed(core, "", final=True)
    assert r["clock"] == len(units)
    assert core.operator_memory["rows"] == [[[6], 4, -1.], [[7], 3, 1.]]
    for g in r["batches"][0]["predictions"]:
        fact, = g["candidates"]
        assert units[fact-1].split()[0] == units[g["claim"]-1].split()[0]
        assert units[fact-1].endswith("q.") == (g["sign"] == -1)


def test_partial_consensus_updates_only_forced_keys(core):
    ext = [f"{h} is {end}." for h in ("alpha", "beta", "gamma")
           for end in ("new p", "p")]
    # The extra coefficient of new forces that sign. The other two stay tied.
    units = [text.replace("new p", "zero tail p").replace("other p", "one tail p")
             for text in TIED] + ext
    r = feed(core, " ".join(units), final=True)
    b, = r["batches"]
    # One positive, one negative in TIED plus another positive leaves three worlds.
    assert b["survivors"] == 3 and not b["writes"]
    units += ext
    b, = feed(core, " ".join(units), final=True)["batches"]
    assert b["survivors"] == 2 and len(b["writes"]) == 6
    assert core.operator_memory["rows"] == [[[6], 6, 1.]]


def test_identical_copies_are_not_unique_addresses(core):
    r = feed(core, " ".join(RESOLVED*2), final=True)
    b, = r["batches"]
    assert b["survivors"] == 1
    assert all(len(g["candidates"]) == 2 for g in b["predictions"])
    assert core.operator_memory["rows"] == [[[6], 8, -1.], [[7], 6, 1.]]


def test_learn_only_whole_suffix_and_exclude_context(core):
    units = [t.replace("new p", "zero tail p").replace("other p", "one tail p")
             for t in RESOLVED]
    units += ["near, noise is zero tail p.", "near, noise is p."]
    b, = feed(core, " ".join(units), final=True)["batches"]
    assert b["skipped"] == [dict(head=16, reason="context")]
    assert core.operator_memory["rows"] == [[[8, 10], 4, -1.], [[9, 10], 3, 1.]]
    assert recognize(core.operator_memory, [10]) == ({}, [])


def test_impossible_or_ambiguous_evidence_preserves_existing_table(core):
    feed(core, " ".join(RESOLVED), final=True)
    initial = core.operator_memory
    conflict = RESOLVED + ["noise is new p.", "noise is p."]
    for units, reason in ((conflict, "inconsistent"), (TIED, "ambiguous")):
        b, = feed(core, " ".join(units), final=True)["batches"]
        assert b["status"] == reason and not b["writes"]
        assert core.operator_memory is initial


def test_repeated_key_on_one_owner_is_not_independent_support(core):
    r = feed(core, "alpha is new p. alpha is p."*10, final=True)
    assert r["batches"][0]["skipped"] == [dict(head=11, reason="rare_suffix")]
    assert not hasattr(core, "operator_memory")


def test_track_removal_rechecks_support(core):
    text = "alpha is new p. alpha is q. beta is new p. beta is q."
    text += "gamma is new p. gamma is q. gamma is other p. gamma is p."
    text += "delta is new p. noise is new p. noise is r."
    b, = feed(core, text, final=True)["batches"]
    assert b["status"] == "no_evidence"
    assert {e["head"]: e["reason"] for e in b["skipped"]} == {
        11: "rare_suffix", 12: "rare_suffix", 13: "rare_suffix",
        14: "incomplete", 16: "mixed_axes"}
    assert not b["writes"]


def test_no_truncated_search_at_capacity():
    axis = torch.tensor([1.])
    visits = []
    for h in range(3):
        for k in range(model.MAX_KEYS+1):
            visits.append(Visit(len(visits)+1, h, (k,), axis))
            visits.append(Visit(len(visits)+1, h, (), axis))
    state, report = model.reconstruct(visits, None)
    assert report["status"] == "capacity" and report["tested"] == 0 and state is None


def test_no_premature_commit_and_atomic_overflow(core):
    r = feed(core, " ".join(RESOLVED) + "noise?"*(256-len(RESOLVED)))
    assert not r["batches"] and not hasattr(core, "operator_memory")
    with pytest.raises(ValueError, match="budget"):
        feed(core, "noise?", final=True)
    assert core.external_operator_stream.clock == 256
    assert feed(core, "", final=True)["batches"][0]["survivors"] == 1


def test_bad_chunk_rolls_back_and_disable_flushes(core):
    feed(core, "alpha is new p.")
    with pytest.raises(KeyError):
        feed(core, "alpha is q. bogus.", final=True)
    assert core.external_operator_stream.clock == 1
    Flat.configure_online_learning(core, enabled=False)
    assert not hasattr(core, "external_operator_stream")
    with pytest.raises(RuntimeError):
        feed(core, "", final=True)


@pytest.mark.parametrize("other", [Flat.observe_operator_stream, Flat.observe_episodic_stream])
def test_cannot_mix_sessions(core, other):
    feed(core, "alpha")
    with pytest.raises(ValueError):
        other(core, " is q.")
    feed(core, " is q.", final=True)
    other(core, "alpha")
    with pytest.raises(ValueError):
        feed(core, " is q.")


@pytest.mark.parametrize("field,value", [
    ("_evaluation_depth", 1), ("learning_enabled", False),
    ("online_learning_enabled", False), ("external_online_learning_allowed", False)])
def test_eval_freezes_session(core, field, value):
    feed(core, " ".join(RESOLVED))
    setattr(core, field, value)
    with pytest.raises(RuntimeError, match="disabled"):
        feed(core, "", final=True)
    assert core.external_operator_stream.clock == len(RESOLVED)
    assert not hasattr(core, "operator_memory")


def test_input_contract(core):
    with pytest.raises(TypeError):
        feed(core, b"")
    with pytest.raises(TypeError):
        feed(core, "", final=1)
    out = feed(core, "z"*300 + "alpha is q. noise? noise.", final=True)
    assert [r["status"] for r in out["events"]] == ["overflow", "question", "ignored"]
    assert out["batches"][0]["status"] == "no_evidence"

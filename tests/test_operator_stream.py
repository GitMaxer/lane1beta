"""Streaming plasticity, session isolation and unaligned sensory input."""
from types import SimpleNamespace

import pytest
import torch

from ziwago.cognition.language.operator_memory import recognize
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat


@pytest.fixture
def make_core():
    def create():
        x = torch.eye(64, dtype=torch.float64)
        x[2] = -x[1]
        tokens = {"alpha":4, "beta":5, "is":10, "new":11, "word":12,
                  "p":1, "q":2, "r":3, "noise":7, ".":13}
        core = SimpleNamespace(learning_enabled=True, online_learning_enabled=True,
                               external_online_learning_allowed=True, _evaluation_depth=0,
                               vsa_encoder=SimpleNamespace(project_token_to_cortex=lambda i: x[i]),
                               encode_text=lambda s:[tokens[w] for w in s.replace(".", " .").split()],
                               clause_content_ids=lambda seq:[i for i in seq if i not in (10,13)],
                               decode_token=lambda i:"." if i==13 else " x",
                               multiscale_basis=x[[1,3]], reciprocal_context=x[10])
        return core
    return create


def feed(core, text="", **opts):
    return Flat.observe_operator_stream(core, text, **opts)


def test_delayed_crossed_links_in_both_directions(make_core):
    core = make_core()
    r = feed(core, "alpha is new word p. beta is q. noise. beta is new q. alpha is q.", final=True)
    assert [(e["at"],e["previous"],e["fact_first"],e["agreement"]) for e in r["events"]
            if e["status"] == "updated"] == [(4,2,True,1.),(5,1,False,-1.)]
    assert not r["unmatched"] and not hasattr(core,"external_operator_stream")
    old = make_core()
    Flat.observe_operator_pair(old, "beta is new q.", "beta is q.")
    Flat.observe_operator_pair(old, "alpha is new word p.", "alpha is q.")
    assert old.operator_memory == core.operator_memory


def test_splitting_any_character_including_a_word_is_invariant(make_core):
    text = " alpha is new p.\nnoise? beta is new q! beta is q. alpha is q"
    single = make_core()
    expected = feed(single,text,final=True)
    for i in range(len(text)+1):
        core = make_core()
        a = feed(core, text[:i])
        b = feed(core, text[i:], final=True)
        assert a["events"]+b["events"] == expected["events"]
        assert b["clock"] == 5 and not b["unmatched"]
        assert core.operator_memory == single.operator_memory


def test_no_lookahead_and_no_reuse(make_core):
    core = make_core()
    assert feed(core, "alpha is new p. alpha is q")["clock"] == 1
    assert not hasattr(core, "operator_memory")
    assert feed(core, ".")["events"][0]["status"] == "updated"
    r = feed(core, "alpha is q. alpha is q.", final=True)
    assert r["unmatched"] == [3]
    assert core.operator_memory["rows"] == [[[11],1,-1.]]


def test_conflicting_descriptions_abstain_then_recover(make_core):
    core = make_core()
    r = feed(core,"alpha is new p. alpha is word q. alpha is q. alpha is new p. alpha is q.")
    assert [e["status"] for e in r["events"]] == [
        "pending","conflict","discarded","pending","updated"]
    assert core.operator_memory["rows"] == [[[11],1,-1.]]


@pytest.mark.parametrize("delay", [1,3,8])
def test_exact_temporal_boundary_and_aging_by_questions(make_core, delay):
    for extra in range(2):
        core = make_core()
        r = feed(core, "alpha is new p." + "alpha is p?"*(delay-1+extra) + "alpha is q.",
                 max_delay=delay, final=True)
        last = r["events"][-1]
        if extra:
            assert last["expired"] == [1] and last["status"] == "pending"
            assert not hasattr(core, "operator_memory")
        else:
            assert last["delay"] == delay and last["status"] == "updated"


def test_repeated_rivals_do_not_extend_horizon(make_core):
    core = make_core()
    r = feed(core,"alpha is new p. alpha is word p. alpha is q.", max_delay=1)
    assert r["events"][-1]["expired"] == [1]
    assert not hasattr(core,"operator_memory")


def test_cross_axis_and_question_are_not_confirmation(make_core):
    core = make_core()
    r = feed(core,"alpha is new p. alpha is q? alpha is r. beta is q.", final=True)
    assert [e["status"] for e in r["events"]] == ["pending","question","ambiguous","pending"]
    assert not hasattr(core,"operator_memory")


def test_overflow_never_learns_from_suffix(make_core):
    core = make_core()
    feed(core, "x"*4096)
    assert not core.external_operator_stream.partial
    r = feed(core,"alpha is new p. alpha is q.",final=True)
    assert [e["status"] for e in r["events"]] == ["overflow","pending"]
    assert not hasattr(core, "operator_memory")


def test_disable_flushes_partial_text_and_pending_observations(make_core):
    core = make_core()
    feed(core,"alpha is new p. alph")
    Flat.configure_online_learning(core,enabled=False)
    assert not hasattr(core,"external_operator_stream")
    with pytest.raises(RuntimeError, match="disabled"):
        feed(core,"alpha is q.")
    Flat.configure_online_learning(core, enabled=True)
    assert feed(core,"alpha is q.",final=True)["unmatched"] == [1]
    assert not hasattr(core,"operator_memory")


@pytest.mark.parametrize("field,value", [
    ("learning_enabled",False), ("online_learning_enabled",False),
    ("external_online_learning_allowed",False), ("_evaluation_depth",1),
])
def test_no_writes_or_aging_in_evaluation(make_core,field,value):
    core = make_core()
    feed(core,"alpha is new p.")
    setattr(core,field,value)
    with pytest.raises(RuntimeError,match="disabled"):
        feed(core,"alpha is q.",final=True)
    assert core.external_operator_stream.clock == 1
    assert not hasattr(core,"operator_memory")


def test_chunk_atomicity_and_validated_delay(make_core):
    core = make_core()
    feed(core,"alpha is new p.")
    with pytest.raises(KeyError):
        feed(core,"alpha is q. bogus.", final=True)
    assert not hasattr(core,"operator_memory") and core.external_operator_stream.clock == 1
    for delay in (True, 1, 0, 9):
        with pytest.raises(ValueError):
            feed(core,max_delay=delay)
    with pytest.raises(TypeError):
        feed(core,b"audio")
    assert feed(core,"alpha is q.",final=True)["events"][0]["status"] == "updated"


def test_sign_can_be_learned_again_across_distinct_sessions(make_core):
    core = make_core()
    for _ in range(3):
        feed(core,"alpha is new word p. noise. alpha is q.",final=True)
    assert recognize(core.operator_memory,[11,12])[0] == {0:1,1:-1}
    for _ in range(16):
        feed(core,"alpha is p. noise. alpha is new word p.",final=True)
    assert recognize(core.operator_memory,[11,12])[0] == {0:1,1:1}

"""Paired observations can modify sign, never the vocabulary or the decoder."""
import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from ziwago.cognition.language import operator_memory as op
from ziwago.cognition.language.signed import scope_trace
from ziwago.cortex.moe_cortex import export_runtime_tree, load_runtime_tree
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat


@pytest.fixture
def core():
    # 1 and 2 are opposite directions on one sensory axis, 3 is orthogonal.
    x = torch.eye(64, dtype=torch.float64)
    x[2] = -x[1]
    words = {10:" is", 11:" not", 12:" but", 13:".", 15:",", 16:" foo"}
    return SimpleNamespace(
        learning_enabled=True, online_learning_enabled=True,
        external_online_learning_allowed=True, _evaluation_depth=0,
        vsa_encoder=SimpleNamespace(project_token_to_cortex=lambda i: x[i]),
        encode_text=lambda s: list(map(int, s.split())),
        clause_content_ids=lambda seq: [t for t in seq if t not in words],
        decode_token=lambda i: words.get(i, " x"),
        multiscale_basis=x[[1,3]], reciprocal_context=x[10], get_vec64=lambda i: x[i],
        QUERY_PREPARATION_MODES=Flat.QUERY_PREPARATION_MODES,
        compute_clause_attractor_poles=Mock(return_value=[x[6]]),
        _language_concept_labels=lambda _: [], _transmit_temporal_vector=Mock(side_effect=lambda y: y),
        _prepare_language_sequence=Mock())


def observe(core, stem="16", outcome="2"):
    return Flat.observe_operator_pair(core, f"0 10 {stem} 1 13", f"0 10 {outcome} 13")


def test_support_confidence_and_reversal_in_place(core):
    assert observe(core)["changes"] == [dict(ids=[16], support=1, error=-1., weight=-1.)]
    assert observe(core)["changes"][0]["error"] == 0.
    assert op.recognize(core.operator_memory, [16]) == ({}, [])
    observe(core)
    assert op.recognize(core.operator_memory, [16])[0] == {0:-1}
    change = observe(core, outcome="1")["changes"][0]
    assert change == dict(ids=[16], support=4, error=2., weight=-.5)
    assert op.recognize(core.operator_memory, [16]) == ({}, [])
    for _ in range(24):
        observe(core, outcome="1")
    assert op.recognize(core.operator_memory, [16])[0] == {0:1}


def test_closed_phrases_and_conflicting_shared_fragment(core):
    for modifier in (30,31,32,33):
        observe(core, f"{modifier} 16 12")
        observe(core, f"{modifier} 17 12", "1")
    saved = copy.deepcopy(core.operator_memory)
    assert op.recognize(saved, [16,17,18,12]) == ({}, [])
    effects, matches = op.recognize(saved, [16,12,1,12,17,12,2])
    assert effects == {0:1, 1:-1, 4:1, 5:1}
    assert [m["support"] for m in matches] == [4,4]
    # The internal boundary is consumed by the learned phrase.
    events = scope_trace("foo but x but bar but y".split(), [2,6], effects=effects)
    assert events == [(-1,None,0),(1,None,0)]
    assert core.operator_memory == saved


def test_cold_literal_off_and_no_credit_during_generation(core):
    def read():
        trace = {}
        # 0 is also the terminal cue. A planted key across it must be invisible.
        Flat._prepare_language_query(
            core, "0 10 11 1 12 3 13 5 0", core.get_vec64(6),
            query_preparation_mode="induced", successor_report=trace)
        return trace

    assert read()["selected_lag"] == 1
    assert not hasattr(core, "operator_memory")
    for _ in range(3):
        observe(core, "11")
    core.operator_memory["rows"].append([[5,0], 4, -1.])
    frozen = copy.deepcopy(core.operator_memory)
    trace = read()
    assert trace["selected_lag"] == 2 and trace["signed"]["before"] == 1
    assert trace["operators"] == [dict(start=2, ids=[11], support=3, weight=-1.)]
    assert core.operator_memory == frozen
    assert core._transmit_temporal_vector.call_count == 2
    torch.testing.assert_close(core._transmit_temporal_vector.call_args.args[0], core.get_vec64(3))


@pytest.mark.parametrize("flag,disabled", [
    ("learning_enabled",False), ("online_learning_enabled",False),
    ("external_online_learning_allowed",False), ("_evaluation_depth",1),
])
def test_disabled_and_evaluation_forbid_plasticity(core,flag,disabled):
    setattr(core, flag, disabled)
    with pytest.raises(RuntimeError, match="disabled"):
        observe(core)
    assert not hasattr(core, "operator_memory")


@pytest.mark.parametrize("a,b,status", [
    ("0 10 16 1", "4 10 2", "unaligned"),  # different head
    ("0 10 16 1", "0 10 3", "ambiguous"),  # different axis
    ("0 10 1", "0 10 2", "unaligned"),  # empty span
    ("0 10 16 1 2", "0 10 2", "unaligned"),
    ("0 10 16 1", "0 10 16 2", "unaligned"),
    ("0 10 16 15 1", "0 10 2", "unaligned"),
    ("0 10 16 4 10 1", "0 10 2", "unaligned"),
    ("0 10 16 1 13 5", "0 10 2", "unaligned"),
])
def test_reject_ambiguous_pairs_without_mutation(core,a,b,status):
    observe(core)
    saved = copy.deepcopy(core.operator_memory)
    assert op.observe_pair(core,a,b)["status"] == status
    with pytest.raises(ValueError):
        op.observe_pair(core, a+"?", b)
    assert core.operator_memory == saved


def test_bounded_recency_and_repeated_fragment_counts_once():
    state, changes = op._update(None, [1,1,1,1], -1.)
    assert len(changes) == 3 and all(c["support"] == 1 for c in changes)
    for i in range(2, op.CAPACITY+2):
        state,_ = op._update(state, [i], 1.)
    assert len(state["rows"]) == op.CAPACITY
    assert (1,) not in op.validated_index(state)
    state,_ = op._update(state, [2], -1.)
    state,_ = op._update(state, [500], 1.)
    assert (2,) in op.validated_index(state) and (3,) not in op.validated_index(state)


def test_portable_data_only_state(core):
    for _ in range(3):
        observe(core)
    saved = export_runtime_tree(core.operator_memory)
    observe(core, outcome="1")
    restored = load_runtime_tree(None, saved)
    assert restored != core.operator_memory
    assert op.recognize(restored, [16])[0] == {0:-1}


@pytest.mark.parametrize("bad", [
    {"version":2,"rows":[]}, {"version":True,"rows":[]},
    {"version":1,"rows":[[[1], 0, 0.]]}, {"version":1,"rows":[[[1], 1, float("nan")]]},
    {"version":1,"rows":[[[2], 1, -1.],[[2], 1, -1.]]},
    {"version":1,"rows":[[[0,1,2,3], 3, 1.]]}, {"version":1,"rows":[[[-1], 1, 1.]]},
])
def test_bad_state_rejected(bad):
    with pytest.raises(ValueError):
        op.recognize(bad, [1])


@pytest.mark.parametrize("seed", [71,83])
def test_continual_reversal_from_frozen_memory(seed):
    """Reuse recorded feedback to test adaptation without resetting B.

    This exercises plasticity and recognition only, not free generation.
    """
    import json
    from tools.probes.audit_operator import REPORT

    events = [json.loads(s) for s in (REPORT/f"seed{seed}"/"trace.jsonl").read_bytes().splitlines()]
    state = next(e["memory"] for e in events if e["kind"] == "freeze" and e["stage"] == "B")
    switched = [e for e in events if e["kind"] == "learn" and e["stage"] == "E"]
    # Identify the changed fragments from the two recorded streams alone.
    original = {e["statement"]:e["observation"] for e in events
                if e["kind"] == "learn" and e["stage"] == "B"}
    changed = [e for e in switched if original[e["statement"]] != e["observation"]]
    keys = [e["receipt"]["statement_ids"][3:-2] for e in changed[:2]]
    assert len(changed) == 8 and len(keys) == 2

    def sign(key):
        return op.recognize(state, key)[0].get(len(key)-1, 0)

    history = [[sign(key)] for key in keys]
    for e in switched*3:
        r = e["receipt"]
        span = r["statement_ids"][3:-2]
        state, _ = op._update(state, span, 1. if r["agreement"] > 0 else -1.)
        for key, series in zip(keys, history, strict=True):
            if span[-len(key):] == key:
                series.append(sign(key))
    assert history == [[-1]+[0]*11+[1], [1]+[0]*11+[-1]]


def test_invalid_snapshot_stops_before_restoring_a_live_owner(core):
    state = {"runtime_version":19,
             "core":{"operator_memory":{"version":1,"rows":[[[1], 3, 2.]]}},
             "moe_cortex":{"state":{}}, "spiking_language_loop":{}}
    with pytest.raises(ValueError, match="Invalid operator statistics"):
        Flat._validate_runtime_state_snapshot(core, state)
    assert not hasattr(core, "operator_memory")

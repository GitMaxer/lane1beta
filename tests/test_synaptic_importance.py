"""Causal controls using the actual Cortex, Mesh and Coincidence decoder."""
from copy import deepcopy
import json

import pytest
import torch

from tools.experiment_synaptic_importance import probes, train_fixture
from tools.probes import synaptic_importance as probe
from ziwago.organism.trainer_handoff import data_sha256


@pytest.fixture(scope="module")
def circuit():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield train_fixture(seed=19, width=1)
    finally:
        torch.set_num_threads(threads)


def measure(loop, category=0, pre=0):
    return probe.probe_synaptic_importance(loop, *probes(category), zone=0, post=0, pre=pre)


def test_removing_only_cue_changes_later_decision_at_fixed_query(circuit):
    result = measure(circuit)
    assert result["diagnosis_only"] and not result["release_permitted"]
    assert result["restored_matches"] == result["summary"]["eligible"] == 2
    assert result["summary"]["lost"] == 2
    for case in result["cases"]:
        cue, query = case["ticks"]
        assert cue["exposed"] and not query["exposed"]
        assert cue["spike_flips"] == 1 and query["spike_flips"] == 0
        assert cue["mesh_l1"] > 0 and query["score_l1"] > 0
        assert case["intact"]["correct"] and not case["ablated"]["correct"]
        assert case["margin_drop"] > 0 and case["nll_increase"] > 0
    json.dumps(result, allow_nan=False)


def test_same_weight_unexposed_contact_and_rng_are_unchanged(circuit):
    loop = deepcopy(circuit)
    loop.moe_cortex.columns[0].pyr._noise_seed = None
    loop.moe_cortex.columns[0].pyr.cfg.stochastic = True
    state = torch.get_rng_state()
    before = data_sha256((loop.export_state_dict(), loop.moe_cortex.export_state_dict()))
    r = measure(loop, pre=6)
    assert r == measure(loop, pre=6)
    assert r["edge"]["slow"] == 2
    assert r["summary"]["spike_flips"] == 0
    assert all(c["intact"] == c["ablated"] for c in r["cases"])
    assert all(not t["exposed"] for c in r["cases"] for t in c["ticks"])
    assert torch.equal(torch.get_rng_state(), state)
    assert data_sha256((loop.export_state_dict(), loop.moe_cortex.export_state_dict())) == before


def test_redundant_afferent_changes_spikes_but_preserves_association(circuit):
    loop = train_fixture(seed=19, width=2)
    result = measure(loop)
    assert result["summary"]["retained"] == 2
    assert result["summary"]["spike_flips"] == 2
    assert result["summary"]["changed_decisions"] == 0


def test_missing_cue_cannot_prove_retention_even_if_query_guess_is_right(circuit):
    case = measure(circuit, category=0)["cases"][0]
    # With all cue inputs removed the same guess must not count as memory.
    pair = probes(0)[0][:1]
    pair[:, 0].zero_()
    guess = case["ablated"]["winner"]
    report = probe.probe_synaptic_importance(circuit, pair, [guess], zone=0, post=0, pre=0)
    assert report["summary"]["intact_correct"] == 1
    assert report["summary"]["eligible"] == 0
    assert report["summary"]["retention"] is None


def test_tied_query_does_not_select_first_token(circuit):
    loop = deepcopy(circuit)
    loop.w_projector.zero_()
    report = measure(loop)
    answer = report["cases"][0]["intact"]
    assert answer["query_event"] and answer["tied"] and answer["winner"] is None
    assert report["summary"]["eligible"] == 0


@pytest.mark.parametrize("coord", [(-1, 0, 0), (0, 128, 0), (0, 0, 64), (False, 0, 0)])
def test_bad_coordinate(circuit, coord):
    zone, post, pre = coord
    with pytest.raises(ValueError):
        probe.probe_synaptic_importance(circuit, *probes(0), zone=zone, post=post, pre=pre)


def test_inactive_contact_and_bad_trials(circuit):
    loop = deepcopy(circuit)
    loop.moe_cortex.columns[0].w_ff.mask[0, 0] = False
    with pytest.raises(ValueError, match="active FF"):
        measure(loop)
    pairs, labels = probes(0)
    for x, y in ((pairs, [999, 999]), (pairs[:1], labels), (pairs * float("nan"), labels)):
        with pytest.raises(ValueError):
            probe.probe_synaptic_importance(circuit, x, y, zone=0, post=0, pre=0)


def test_failed_restored_control_rejects_result(circuit, monkeypatch):
    replay = probe._replay

    def broken(loop, pair, edge, arm):
        frames = replay(loop, pair, edge, arm)
        if arm == "restored":
            frames[0]["scores"][0] += 1
        return frames

    monkeypatch.setattr(probe, "_replay", broken)
    with pytest.raises(RuntimeError, match="Restored control"):
        measure(circuit)


def test_fast_weight_and_sparse_transmission_gate(circuit):
    loop = deepcopy(circuit)
    col = loop.moe_cortex.columns[0]
    syn = col.w_ff
    syn.w_slow[0, 0] = 0.0
    syn.w_fast[0, 0] = 2.0
    syn.enable_block_sparse = True
    assert measure(loop)["summary"]["cue_exposed"] == 2
    col.pyr.v_a.fill_(col.pyr.cfg.e_l - 10.0)
    closed = measure(loop)
    assert closed["summary"]["cue_exposed"] == 0
    assert closed["summary"]["spike_flips"] == 0


def test_pending_teaching_receipt_is_not_discarded(circuit):
    loop = deepcopy(circuit)
    x = probes(0)[0][0, 0]
    out = loop.moe_cortex.step(x_in=x, learn=False)
    out.language_onset = True
    loop.predict(out, loop.token_ids)
    with pytest.raises(RuntimeError, match="outstanding SLL prediction"):
        measure(loop)


def test_noncontact_weight_mutation_rejected(circuit, monkeypatch):
    present = probe.presentation
    def mutate(loop, x, **kwargs):
        result = present(loop, x, **kwargs)
        loop.moe_cortex.columns[1].w_rec.w_slow[0, 0] += 1
        return result
    monkeypatch.setattr(probe, "presentation", mutate)
    with pytest.raises(RuntimeError, match="Weights or intervention changed"):
        measure(circuit)

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from test_v19_spiking_language import tiny_core
from ziwago.app.data import TokenizedDialogPair
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.integrated import IntegrationConfig


def tiny_cfg(**kwargs) -> HippocampusCfg:
    values = {"n_ec": 16, "n_dg": 48, "n_ca3": 64}
    values.update(kwargs)
    return HippocampusCfg(**values)


def bipolar(size: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.where(torch.rand((1, size), generator=generator) < 0.5,
                       torch.ones((1, size)), -torch.ones((1, size)))


def _language_episode(key: str, query_seed: int, context: torch.Tensor):
    generator = torch.Generator().manual_seed(query_seed)
    return {
        "query": torch.randn(64, generator=generator),
        "target_ids": [query_seed, 50256],
        "key": key,
        "query_context": context.clone(),
    }


def test_dg_k_wta_keeps_exact_budget_when_all_drives_tie():
    hippo = Hippocampus(tiny_cfg(dg_sparsity=0.1), seed=1)
    hippo.w_ec_dg.zero_()
    hippo.dg_thresh.zero_()

    code = hippo.dg_code(torch.zeros(1, hippo.cfg.n_ec), track_usage=True)

    expected_k = max(1, int(hippo.cfg.dg_sparsity * hippo.cfg.n_dg))
    assert int(code.sum()) == expected_k
    assert int((hippo.dg_usage > 0).sum()) == expected_k
    assert float(hippo.dg_usage.sum()) == pytest.approx(float(expected_k))


def test_constant_ca3_baselines_do_not_write_or_bridge_sequence_memory():
    hippo = Hippocampus(tiny_cfg(), seed=2)
    hippo.ca3_store(bipolar(hippo.cfg.n_ca3, seed=3))
    weights_before = hippo.w_ca3.clone()
    sequence_before = hippo.w_ca3_seq.clone()
    stored_before = hippo.n_stored
    assert hippo._prev_ca3_act is not None

    hippo.ca3_store(torch.zeros(1, hippo.cfg.n_ca3))
    hippo.ca3_store(torch.full((1, hippo.cfg.n_ca3), 0.25))

    assert torch.equal(hippo.w_ca3, weights_before)
    assert torch.equal(hippo.w_ca3_seq, sequence_before)
    assert hippo.n_stored == stored_before
    assert hippo._prev_ca3_act is None

    assoc_before = hippo.w_ca3_assoc.clone()
    hippo.ca3_store_pair(bipolar(hippo.cfg.n_ca3, seed=14),
                         torch.full((1, hippo.cfg.n_ca3), 0.5))
    assert torch.equal(hippo.w_ca3_assoc, assoc_before)
    assert hippo.n_stored == stored_before


def test_read_only_physical_event_breaks_ca3_sequence_adjacency():
    hippo = Hippocampus(tiny_cfg(), seed=4)
    first = bipolar(hippo.cfg.n_ca3, seed=5)
    second = bipolar(hippo.cfg.n_ca3, seed=6)
    hippo.ca3_store(first)
    assert hippo._prev_ca3_act is not None

    ec = torch.randn(1, hippo.cfg.n_ec, generator=torch.Generator().manual_seed(7))
    hippo.step(ec, ach=0.5, adenosine=0.0, learn=False)
    sequence_before = hippo.w_ca3_seq.clone()
    hippo.ca3_store(second)

    assert torch.equal(hippo.w_ca3_seq, sequence_before)


def test_ca1_novelty_is_computed_before_current_ca3_commit():
    cfg = tiny_cfg()
    read_only = Hippocampus(cfg, seed=8)
    learning = Hippocampus(cfg, seed=8)
    ec = torch.randn(1, cfg.n_ec, generator=torch.Generator().manual_seed(9))

    expected = read_only.step(ec, ach=0.7, adenosine=0.1, learn=False)
    observed = learning.step(ec, ach=0.7, adenosine=0.1, learn=True)

    assert observed.mismatch == pytest.approx(expected.mismatch, abs=1e-7)
    assert learning.n_stored == 1
    assert read_only.n_stored == 0
    assert float(learning.w_ca3.norm()) > 0.0


def test_query_context_is_the_fourth_dht_address_and_store_context_is_explicit():
    hippo = Hippocampus(tiny_cfg(), seed=10)
    ec = torch.randn(1, hippo.cfg.n_ec, generator=torch.Generator().manual_seed(11))
    dg = hippo.dg_code(ec)
    ca3 = torch.relu(dg @ hippo.w_dg_ca3.t())
    context_a = torch.zeros(hippo.cfg.n_ec)
    context_b = torch.ones(hippo.cfg.n_ec)

    codes_a = hippo.modality_codes(ec, dg, ca3, context=context_a)
    codes_b = hippo.modality_codes(ec, dg, ca3, context=context_b)
    assert codes_a[:3] == codes_b[:3]
    assert codes_a[3] != codes_b[3]

    assert hippo.store_episode(ec, dg, ca3, 0.5, 0.2,
                               language_payload=_language_episode("context-test", 12, context_a),
                               context=context_a)
    dht_id = hippo.episodes[-1][5]["dht_episode_id"]
    assert hippo.vsa_dht.episode_slot_codes[dht_id] == tuple(codes_a)


def test_record_credit_uses_saved_query_context_after_later_context_updates():
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1))
    life = core.life
    life.training_active = True
    first = life.tick(core, torch.ones(64) * 0.1)
    query_state = life._last_hippo.hippo
    query_context = life.hippo.episodic._context_ema.detach().clone()
    address_state = {
        "ec": query_state.ec.detach().clone(),
        "dg": query_state.dg.detach().clone(),
        "ca3": query_state.ca3.detach().clone(),
        "context": query_context,
    }
    expected_codes = life.hippo.episodic.modality_codes(
        address_state["ec"], address_state["dg"], address_state["ca3"],
        context=query_context)

    later = life.tick(core, torch.ones(64) * -0.7)
    assert not torch.equal(life.hippo.episodic._context_ema, query_context)
    payload = {
        "query": torch.ones(64), "target_ids": [1, 50256], "key": "saved-query-context",
        "hippocampal_address_state": address_state,
    }
    assert life.record_credit(core, torch.ones(64), later, loss=0.5,
                              language_episode=payload, store_hippocampus=True)
    stored_id = life.hippo.episodic.episodes[-1][5]["dht_episode_id"]
    assert life.hippo.episodic.vsa_dht.episode_slot_codes[stored_id] == tuple(expected_codes)


def test_dht_link_repair_rejects_mismatched_and_reused_ids():
    hippo = Hippocampus(tiny_cfg(), seed=13)
    contexts = [torch.zeros(hippo.cfg.n_ec), torch.ones(hippo.cfg.n_ec)]
    records = []
    for index, context in enumerate(contexts):
        generator = torch.Generator().manual_seed(20 + index)
        ec = torch.randn(1, hippo.cfg.n_ec, generator=generator)
        dg = torch.zeros(1, hippo.cfg.n_dg)
        dg[0, index] = 1.0
        ca3 = torch.randn(1, hippo.cfg.n_ca3, generator=generator)
        payload = _language_episode(f"repair-{index}", 30 + index, context)
        dht_id = hippo.vsa_dht.store_composite_episode(
            hippo.modality_codes(ec, dg, ca3, context=context), salience=1.0)
        records.append([ec, dg, ca3, 0.5, 0.2, {**payload, "dht_episode_id": dht_id}])
    hippo.episodes = records
    hippo.episode_epochs = [0, 0]
    expected_ids = [record[5]["dht_episode_id"] for record in records]
    records[0][5]["dht_episode_id"] = expected_ids[1]
    records[1][5]["dht_episode_id"] = expected_ids[1]

    result = hippo.repair_language_episode_dht_links()

    assert [record[5]["dht_episode_id"] for record in records] == expected_ids
    assert result["unlinked_remaining"] == 0
    assert result["linked_to_existing_dht"] == 1
    assert result["new_dht_entries"] == 0


def test_legacy_dht_repair_reports_unrecoverable_query_context():
    hippo = Hippocampus(tiny_cfg(), seed=39)
    ec = torch.randn(1, hippo.cfg.n_ec, generator=torch.Generator().manual_seed(40))
    dg = torch.zeros(1, hippo.cfg.n_dg)
    dg[0, 0] = 1.0
    ca3 = torch.randn(1, hippo.cfg.n_ca3, generator=torch.Generator().manual_seed(41))
    payload = {"query": torch.ones(64), "target_ids": [1], "key": "legacy-context"}
    dht_id = hippo.vsa_dht.store_composite_episode(hippo.modality_codes(ec, dg, ca3))
    hippo.episodes = [[ec, dg, ca3, 0.1, 0.2, {**payload, "dht_episode_id": dht_id}]]

    result = hippo.repair_language_episode_dht_links()

    assert result["legacy_context_unavailable"] == 1


def test_training_module_scope_routes_hippocampal_learning_independently():
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1))
    core.learning_enabled = True
    life = core.life
    life.training_active = False
    observed_learn_flags = []
    original_step = life.hippo.episodic.step

    def observe_step(*args, **kwargs):
        observed_learn_flags.append(bool(kwargs.get("learn", True)))
        return original_step(*args, **kwargs)

    life.hippo.episodic.step = observe_step
    x = torch.randn(64, generator=torch.Generator().manual_seed(40))
    life.tick(core, x, hippocampal_learning_override=False)
    assert observed_learn_flags[-1] is False
    assert life.hippo.episodic.n_stored == 0

    life.tick(core, x, hippocampal_learning_override=True)
    assert observed_learn_flags[-1] is True
    assert life.hippo.episodic.n_stored == 1


def test_training_wave_passes_module_scope_to_query_and_token_routes():
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1))
    core.last_chemistry_actuation = {}
    core._episodic_language_votes = lambda *_args, **_kwargs: ({}, "missing")
    query_flags = []
    token_flags = []
    original_prepare = core._prepare_language_query

    def capture_prepare(*args, **kwargs):
        query_flags.append(kwargs.get("hippocampal_learning_override"))
        return original_prepare(*args, **kwargs)

    core._prepare_language_query = capture_prepare

    def capture_components(*_args, **kwargs):
        token_flags.append(kwargs.get("hippocampal_learning"))
        return (
            {"spiking": torch.zeros(64)},
            SimpleNamespace(combined_spikes=torch.zeros((1, 32)), active_expert_ids=[]),
            torch.zeros(64), [],
        )

    core._language_token_components = capture_components
    core.life.record_credit = lambda *_args, **_kwargs: False
    core.spiking_language_loop.learn = lambda *_args, **_kwargs: {}
    pair = TokenizedDialogPair("i17_scope", [1, 3], [1, 2])

    core.train_wave_with_neuromodulator_reward([pair], training_modules=["spiking"])
    assert query_flags[-1] is False
    assert token_flags and all(flag is False for flag in token_flags)

    token_flags.clear()
    core.train_wave_with_neuromodulator_reward([pair], training_modules=["hippocampus"])
    assert query_flags[-1] is True
    assert token_flags and all(flag is True for flag in token_flags)

def test_wave11_replay_eviction_releases_language_dedup_without_erasing_dht():
    h=Hippocampus(tiny_cfg(),seed=10); h.max_episodes=2
    ec=torch.randn(1,h.cfg.n_ec,generator=torch.Generator().manual_seed(11)); dg=h.dg_code(ec); ca3=torch.relu(dg@h.w_dg_ca3.t())
    def put(key,error):
        p=None if key is None else {'query':torch.zeros(64),'target_ids':[11],'key':key}
        return h.store_episode(ec,dg,ca3,error,0.,language_payload=p)
    assert put('evicted',.01); old_id=h.episodes[-1][5]['dht_episode_id']
    assert put('kept',1.); assert not put('kept',1.)
    h.episodes=list(h.episodes) # simulate list replacement during restore
    assert put(None,.5)
    assert 'evicted' not in h._episode_keys
    assert old_id in h.vsa_dht.episodes_vsa
    assert put('evicted',.8)
    assert len(h.episodes)==len(h.episode_epochs)==2
    assert h._episode_keys=={str(ep[5]['key']) for ep in h.episodes if len(ep)>5}

def test_wave11_dht_capacity_expiry_clears_link_not_replay_payload():
    h=Hippocampus(tiny_cfg(),seed=10);h.max_episodes=3; h.vsa_dht.shard_capacity=1
    ec=torch.randn(1,h.cfg.n_ec,generator=torch.Generator().manual_seed(11));dg=h.dg_code(ec);ca3=torch.relu(dg@h.w_dg_ca3.t())
    for key in ('one','two'):
        assert h.store_episode(ec,dg,ca3,.7,.2,language_payload={'query':torch.zeros(64),'target_ids':[11],'key':key})
    assert len(h.episodes)==2 and len(h.vsa_dht.episodes_vsa)==1
    assert 'dht_episode_id' not in h.episodes[0][5]
    assert h.episodes[1][5]['dht_episode_id'] in h.vsa_dht.episodes_vsa

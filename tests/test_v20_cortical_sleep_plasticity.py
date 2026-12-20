from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch

from ziwago.config import HippocampusCfg, USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import CorticalSynapticMesh, SparselyGatedCorticalMoE
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.integrated import IntegratedOrganism
from ziwago.organism_core import ZiwagoOrganism


def _store_episode(hippo: Hippocampus, seed: int, *, trace=None) -> None:
    ec = torch.randn(1, hippo.cfg.n_ec,
                     generator=torch.Generator().manual_seed(seed))
    payload = None
    if trace is not None:
        payload = {
            "query": torch.zeros(64), "target_ids": [seed],
            "key": f"episode-{seed}", "cortical_traces": {0: trace},
        }
    dg = hippo.dg_code(ec)
    ca3 = torch.relu(dg @ hippo.w_dg_ca3.t())
    hippo.store_episode(ec, dg, ca3, error=0.7, uncertainty=0.2,
                        language_payload=payload)


def test_sws_transfer_reports_weight_movement_and_never_sprouts():
    syn = GenesisSynapse(4, 4, USSynapseCfg(density=0.25), seed=3)
    syn.mask.zero_()
    syn.mask[0, 1] = True
    syn.w_slow.zero_()
    syn.w_fast.zero_()
    syn.w_fast[0, 1] = 0.4

    stats = syn.consolidate(factor=0.5, return_stats=True)
    assert abs(stats["requested_transfer_l1"] - 0.2) < 1e-6
    assert abs(stats["applied_transfer_l1"] - 0.2) < 1e-6
    assert stats["transferred_synapses"] == 1

    before = int(syn.mask.sum())
    pruned, sprouted = syn.structural_plasticity(
        allow_pruning=True, allow_sprouting=False)
    assert pruned == 0
    assert sprouted == 0
    assert int(syn.mask.sum()) == before


def test_rem_coactivity_sprouts_only_supported_missing_edges():
    syn = GenesisSynapse(8, 8, USSynapseCfg(density=0.5), seed=4)
    syn.mask.zero_()
    old_activity = torch.zeros(8)
    fresh_activity = torch.zeros(8)
    old_activity[2] = 1.0
    fresh_activity[5] = 1.0

    added = syn.sprout_from_coactivity(old_activity, fresh_activity,
                                       max_new_edges=4)
    assert added == 1
    assert bool(syn.mask[5, 2])
    assert int(syn.mask.sum()) == 1

    cortex = SparselyGatedCorticalMoE(
        n_columns=2, neurons_per_column=32, n_in=8, seed=5)
    cortex.columns[0].w_rec.mask.zero_()
    sws = cortex.consolidate_sws()
    assert sws["columns_visited"] == 2
    # Three local synapse groups per column plus the mesh's zonal and
    # recurrent paths are consolidated in the same SWS pass.
    assert sws["synapses_visited"] == 8
    assert sws["edges_sprouted"] == 0
    assert sws["synaptic_mesh"]["phase"] == "SWS"
    assert sws["synaptic_mesh"]["sprouting_enabled"] is False

    rem = cortex.sprout_rem_links([
        ({0: old_activity.repeat(4)}, {0: fresh_activity.repeat(4)}),
        (None, {0: fresh_activity.repeat(4)}),
    ])
    assert rem["pairs_with_traces"] == 1
    assert rem["pairs_skipped_missing_trace"] == 1
    assert rem["edges_created"] > 0
    assert rem["pruning_enabled"] is False


def test_sws_pruned_mesh_address_can_be_reborn_without_old_eligibility():
    mesh = CorticalSynapticMesh(n_zones=1, n_population=4,
                                seed=32, connections_per_source=2)
    mesh.zone_targets[0, 0] = torch.tensor([1, 2])
    mesh.zone_connection_weights[0, 0] = torch.tensor([0.7, 0.3])
    mesh.eligibility[0, 0] = torch.tensor([0.2, 0.9])
    mesh.zone_targets[0, 2] = torch.tensor([2, 3])
    mesh.zone_connection_weights[0, 2] = torch.tensor([1.0, 0.0])

    sws = mesh.consolidate_sws(factor=0.0, relative_prune_threshold=0.5)
    assert sws["pruned_by_path"]["zonal"] >= 1
    assert mesh.zone_targets[0, 0, 1] == 2  # zero-weight slot retains its old address
    assert mesh.zone_connection_weights[0, 0, 1] == 0
    assert mesh.eligibility[0, 0, 1] == 0

    old = torch.tensor([1.0, 0.0, 0.0, 0.0])
    fresh = torch.tensor([0.0, 0.0, 1.0, 0.0])
    rem = mesh.sprout_from_episode_traces({0: old}, {0: fresh}, max_new_edges=1)

    assert rem["zonal_edges_created"] == 1
    assert mesh.zone_targets[0, 0, 1] == 2
    assert mesh.zone_connection_weights[0, 0, 1] > 0


def test_rem_zonal_sprouting_uses_projected_mesh_target_coordinates():
    mesh = CorticalSynapticMesh(n_zones=1, n_population=4,
                                seed=37, connections_per_source=2)
    # Local neuron 2 projects to mesh neuron 3; the values deliberately differ.
    mesh.zone_targets[0, 2] = torch.tensor([3, 1])
    mesh.zone_connection_weights[0, 2] = torch.tensor([1.0, 0.0])
    mesh.zone_targets[0, 0] = torch.tensor([0, 1])
    mesh.zone_connection_weights[0, 0] = torch.tensor([1.0, 0.0])
    old, fresh = torch.zeros(4), torch.zeros(4)
    old[0] = 1.0
    fresh[2] = 1.0

    result = mesh.sprout_from_episode_traces({0: old}, {0: fresh}, max_new_edges=1)

    assert result["zonal_edges_created"] == 1
    assert mesh.zone_targets[0, 0, 1].item() == 3
    assert mesh.eligibility[0, 0, 1] == 0


def test_ca3_pruning_keeps_episode_trace_status_and_link_addresses_aligned():
    from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout

    readout = DendriticPlateauMatrixReadout(d_vec=4, d_dend=8, max_pos=4, seed=3)
    readout.w_ca3_attractors = torch.eye(4)
    readout.w_ca3_sdr = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    readout.w_ca3_salience = torch.tensor([0.1, 0.2, 0.3, 0.4])
    readout.w_episode_trace = torch.tensor([
        [10, 11, -1, -1], [20, 21, -1, -1],
        [30, 31, 32, -1], [40, -1, -1, -1]], dtype=torch.int32)
    readout.w_episode_trace_len = torch.tensor([2, -1, 3, 1], dtype=torch.int32)
    readout.w_ca3_episode_links = {0: 1, 1: 2, 2: 3, 3: 0}

    remap = readout.retain_ca3_poles([0, 2, 3])

    assert remap == {0: 0, 2: 1, 3: 2}
    assert torch.equal(readout.w_ca3_attractors, torch.eye(4)[[0, 2, 3]])
    assert torch.equal(readout.w_ca3_sdr[:, 0], torch.tensor([0.0, 8.0, 12.0]))
    assert torch.equal(readout.w_ca3_salience, torch.tensor([0.1, 0.3, 0.4]))
    assert readout.episode_trace(0) == [10, 11]
    assert readout.episode_trace(1) == [30, 31, 32]
    assert readout.episode_trace_status(1) == "unique"
    assert readout.episode_trace(2) == [40]
    assert readout.w_ca3_episode_links == {1: 2, 2: 0}


def test_ca3_sanitization_invalidates_cached_apical_pole_after_compaction():
    import ziwago.organism.flat as flat_module
    from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14

    organism = object.__new__(ZiwagoOrganism)
    organism.learning_enabled = True
    organism._apical_episode_cache = {"key": "stale", "pole_idx": 1, "trace": [99]}
    readout = DendriticPlateauMatrixReadout(d_vec=64, d_dend=8, max_pos=64, seed=10)
    readout.col_to_tok = [10, 11]
    readout.tok_to_col = {10: 0, 11: 1}
    readout.w_dend_out = torch.zeros(8, 2)
    readout.w_core_dend_out = torch.zeros(8, 2)
    readout.w_ca3_attractors = torch.zeros(2, 64)
    readout.w_ca3_attractors[0, 0] = 1.0
    readout.w_ca3_attractors[1, 1] = 1.0
    readout.w_ca3_sdr = torch.zeros(2, 2048)
    readout.w_ca3_sdr[0, 0] = 1.0
    readout.w_ca3_sdr[1, 1] = 1.0
    readout.w_ca3_salience = torch.ones(2)
    readout.w_episode_trace = torch.tensor([[10, -1], [11, -1]], dtype=torch.int32)
    readout.w_episode_trace_len = torch.ones(2, dtype=torch.int32)
    readout.w_ca3_episode_links = {0: 1, 1: 0}
    readout._compute_cortical_sdr2048 = lambda ids, normalize=True: (
        torch.nn.functional.one_hot(torch.tensor(0 if ids[0] == 10 else 1), 2048).float())
    call = {"count": 0}

    def logits_for_pole(_dendrite, _weights, n_active):
        row = (call["count"] // 2) % 2
        call["count"] += 1
        scores = torch.zeros(n_active)
        scores[row] = 1.0
        return scores

    readout._sparse_logits = logits_for_pole
    organism.dendritic_plateau_readout = readout
    organism.get_vec64 = lambda col: torch.nn.functional.one_hot(torch.tensor(col), 64).float()
    organism.decode_token = lambda token_id: "good" if token_id == 10 else "bad"
    organism.decode_tokens = lambda token_ids: " ".join(
        organism.decode_token(token_id) for token_id in token_ids)

    with patch.object(flat_module, "evaluate_grammar_and_artifacts",
                      side_effect=lambda text, min_words: {
                          "grammar_coherent": "good" in text}):
        report = ZiwagoPureSynapticDialogueOrganismV14.execute_sws_ca3_apoptotic_pole_sanitization(
            organism)

    assert report["poles_after"] == 1
    assert torch.equal(readout.w_episode_trace[0], torch.tensor([10, -1], dtype=torch.int32))
    assert readout.w_ca3_episode_links == {}
    assert organism._apical_episode_cache is None


def test_credit_persists_active_column_post_traces():
    hippo = Hippocampus(HippocampusCfg(n_ec=16, n_dg=48, n_ca3=64), seed=6)
    ec = torch.zeros(1, 16)
    dg = hippo.dg_code(ec)
    ca3 = torch.relu(dg @ hippo.w_dg_ca3.t())
    life = object.__new__(IntegratedOrganism)
    life.cfg = SimpleNamespace(replay_capacity=8,
                               meta_replay_priority_enabled=False)
    life.learning_enabled = True
    life.confidence = 0.75
    life.replay = []
    life.replay_evictions = 0
    life._meta_replay_priority_for_credit = 0.0
    life.meta_replay_priority_credit_count = 0
    life.hippo = hippo
    life._last_hippo = SimpleNamespace(
        hippo=SimpleNamespace(ec=ec, dg=dg, ca3=ca3),
        arbiter=SimpleNamespace(novelty_da=0.0),
    )
    post = torch.zeros(1, 32)
    post[0, 7] = 1.0
    core = SimpleNamespace(
        learning_enabled=True,
        chemistry=SimpleNamespace(is_awake=True),
        moe_cortex=SimpleNamespace(
            columns=[SimpleNamespace(_last_s=post, _last_x_ff=torch.ones(8))]),
    )
    cortical_out = SimpleNamespace(active_expert_ids=[0])

    life.record_credit(
        core, torch.zeros(8), cortical_out, 0.3,
        language_episode={"query": torch.zeros(64), "target_ids": [3],
                          "key": "trace-capture"},
        store_hippocampus=True,
    )
    saved = hippo.episodes[0][5]["cortical_traces"][0]
    assert saved.shape == (32,)
    assert saved[7] == 1.0


def test_live_sleep_transition_connects_sws_and_rem_sprouting():
    hippo = Hippocampus(HippocampusCfg(n_ec=16, n_dg=48, n_ca3=64), seed=7)
    for seed in (11, 12, 13):
        trace = torch.zeros(32)
        trace[seed % 32] = 1.0
        _store_episode(hippo, seed, trace=trace)
    first_rem = hippo.rem_recombine()
    assert first_rem["interleaved_pairs"] == 0
    for seed in (14, 15):
        trace = torch.zeros(32)
        trace[(seed + 4) % 32] = 1.0
        _store_episode(hippo, seed, trace=trace)

    cortex = SparselyGatedCorticalMoE(
        n_columns=2, neurons_per_column=32, n_in=8, seed=8)
    cortex.columns[0].w_rec.mask.zero_()
    dual = SimpleNamespace(episodic=hippo, rem_recombine=hippo.rem_recombine)
    life = SimpleNamespace(sleep_report={}, hippo=dual)
    readout = SimpleNamespace(
        w_dend_out=torch.zeros(2, 1), col_to_tok={0: 1},
        shield=SimpleNamespace(consolidate_into_slow_reservoir=lambda *_: 0.0),
    )
    core = SimpleNamespace(
        life=life, chemistry=SimpleNamespace(time_ms=100.0),
        moe_cortex=cortex, dendritic_plateau_readout=readout,
        execute_sws_ca3_apoptotic_pole_sanitization=lambda: {},
    )
    organism = object.__new__(ZiwagoOrganism)
    organism.core_organism = core
    organism._rem_dream = lambda: {"enabled": True}

    ZiwagoOrganism._on_sleep_phase(organism, "nrem", "rem")

    assert life.sleep_report["cortical_sws_consolidation"]["phase"] == "SWS"
    assert life.sleep_report["cortical_sws_consolidation"]["edges_sprouted"] == 0
    rem = life.sleep_report["cortical_rem_sprouting"]
    assert rem["pairs_with_traces"] > 0
    assert rem["edges_created"] > 0
    assert life.sleep_report["hippocampus_sleep"]["rem_cortical_bridge_connected"] is False


def test_production_rem_ages_single_episode_before_next_wake_cohort():
    hippo = Hippocampus(HippocampusCfg(n_ec=16, n_dg=48, n_ca3=64), seed=41)
    _store_episode(hippo, 71)
    assert hippo.episode_epochs == [0]
    assert hippo.sleep_cycle(None, adenosine=0.0, ach=0.2, rem=True)[
        "rem"]["episodes_aged"] == 1
    assert hippo.episode_epochs == [1]

    _store_episode(hippo, 72)
    report = hippo.rem_recombine()
    assert report["fresh_episodes"] == 1
    assert report["old_episodes"] == 1
    assert report["interleaved_pairs"] > 0


def test_live_organism_rem_callback_runs_single_episode_aging():
    hippo = Hippocampus(HippocampusCfg(n_ec=16, n_dg=48, n_ca3=64), seed=42)
    _store_episode(hippo, 81)
    life = SimpleNamespace(
        sleep_report={"hippocampus_swr_gate": {"swr_attempted": False}},
        hippo=hippo, cfg=SimpleNamespace(volume_chemistry_enabled=False),
        xchem=None, last_tick={},
    )
    core = SimpleNamespace(
        life=life, chemistry=SimpleNamespace(time_ms=100.0),
        chemistry_actuation_enabled=False,
        moe_cortex=SimpleNamespace(
            consolidate_sws=lambda **_: {"phase": "SWS"},
            sprout_rem_links=lambda _pairs: {"phase": "REM", "edges_created": 0},
        ),
        dendritic_plateau_readout=SimpleNamespace(
            w_dend_out=torch.zeros((2, 0)), col_to_tok=[],
        ),
        execute_sws_ca3_apoptotic_pole_sanitization=lambda: {},
    )
    organism = object.__new__(ZiwagoOrganism)
    organism.core_organism = core
    organism._rem_dream = lambda: {"enabled": True}

    ZiwagoOrganism._on_sleep_phase(organism, "nrem", "rem")

    assert hippo.episode_epochs == [1]
    report = life.sleep_report["hippocampus_sleep"]
    assert report["rem_skipped_reason"] is None
    assert report["rem"]["episodes_aged"] == 1
    assert report["rem"]["interleaved_pairs"] == 0

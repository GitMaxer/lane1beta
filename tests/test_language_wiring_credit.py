from types import SimpleNamespace

import pytest
import torch

from run_ziwago_v19 import _graph_statements, record_training_graph
from test_v19_spiking_language import tiny_core
from ziwago.config import HippocampusCfg
from ziwago.cortex.genesis_engine import CorticalRelationalWorldGraph
from ziwago.cortex.next16_core import CrossDomainIsomorphismDreamer
from ziwago.organism_core import ZiwagoOrganism
from ziwago.cognition.language.pathway_credit import learn_response_credit, response_reward
from ziwago.memory.dual_hippocampus import DualHippocampus


def test_stored_episode_with_nonpositional_id_votes_in_real_decoder():
    core = tiny_core()
    core.ba44_syntax_enabled = False
    core.tdr_candidate_budget = 2
    core.spiking_language_loop.mode = "disabled"
    q = core.get_vec64(1)
    dual = DualHippocampus(HippocampusCfg(n_ec=32, n_dg=96, n_ca3=64), input_dim=64, seed=9)
    h = dual.episodic
    h.vsa_dht.next_ep_id = 17
    ec = torch.randn(1, 32, generator=torch.Generator().manual_seed(7))
    dg = h.dg_code(ec)
    ca3 = torch.relu(dg @ h.w_dg_ca3.T)
    h.ca3_store(ca3)
    h.ca3_store(ca3)
    dual.store_episode(ec, dg, ca3, error=0, uncertainty=0,
                       language_payload={"key": "train-1", "query": q, "target_ids": [7, 3]})
    recall = SimpleNamespace(**dual.verify(ec))
    assert recall.recalled_episode_ids == [17]
    votes, status = dual.language_evidence(recall, q, [])
    assert status == "supported" and votes[7] > 0
    diagnostic_votes, diagnostic_status, diagnostic = dual.language_evidence(
        recall, q, [], return_diagnostics=True)
    assert diagnostic_status == status and diagnostic_votes == votes
    assert diagnostic["recalled_episode_ids"] == [17]
    assert diagnostic["linked_payload_count"] == 1
    assert diagnostic["prefix_matching_payload_count"] == 1
    assert diagnostic["compared_episode_count"] == 1
    assert diagnostic["episode_comparisons"][0]["strength"] > 0
    assert dual.language_evidence(recall, q, [7])[0].keys() == {3}
    recovered, recovered_status, recovery_diag = dual.language_evidence(
        recall, q, [1], return_diagnostics=True)
    assert recovered_status == "recovered_previous_prefix"
    assert set(recovered) == {3}
    assert recovered[3] < votes[3]
    assert recovery_diag["prefix_recovery_payload_count"] == 1
    assert recovery_diag["prefix_mismatch_total"] == 1
    recall.recalled_episode_ids = [0]
    assert not dual.language_evidence(recall, q, [])[0]
    prior_scores = list(recall.recall_scores)
    dual._language_recall = (dual.tick_n, [17], prior_scores)
    recall.recalled_episode_ids = []
    # The current-tick receipt must be coherent before consulting retained recall.
    # A stale score without a matching ID must never fall back to older evidence.
    assert dual.language_evidence(recall, q, [7]) == ({}, "invalid_recall_receipt")
    recall.recall_scores = []
    assert dual.language_evidence(recall, q, [7])[1] == "supported_previous_tick"
    dual.tick_n += 8
    assert not dual.language_evidence(recall, q, [7])[0]
    recall.recalled_episode_ids = [17]
    recall.recall_scores = prior_scores
    for token in range(8):
        core.dendritic_plateau_readout._ensure_token_col(token)
    core.spiking_language_loop.ensure_tokens(range(8))
    # Same actual DHT recall at the input to each decoder decision.
    core.life.hippo = dual
    core.life._last_hippo = recall
    ids, logits, _, _ = core._language_token_distribution(q, [], 0)
    assert ids == core.spiking_language_loop.token_ids
    assert logits.numel() == len(ids)
    ledger = core.last_chemistry_actuation["evidence_ledger"]
    assert set(ledger["channels"]) == {"mesh_decoder"}
    assert ledger["memory_context_tokens"][:2] == [7, 3]
    assert ledger["context"]["episodic_norm"] > 0
    core.episodic_token_evidence_enabled = False
    core._language_token_distribution(q, [], 0)
    ledger = core.last_chemistry_actuation["evidence_ledger"]
    assert ledger["recall"] == "disabled"
    assert ledger["context"]["episodic_norm"] == 0
    assert set(ledger["channels"]) == {"mesh_decoder"}


def test_legacy_additive_path_credit_is_retired_for_mesh_decoder():
    core = tiny_core()
    core.chemistry_path_policy_weights = torch.zeros(4, 3)
    policy_before = core.chemistry_path_policy_weights.clone()
    scales_before = core.evidence_log_scales.clone()
    tick = core.chemistry.tick
    result = learn_response_credit(core, "What neurons", [1, 2], seed=2, budget=3)
    assert result["status"] == "retired_single_mesh_decoder"
    assert result["weights_updated"] is False
    assert core.chemistry.tick == tick
    torch.testing.assert_close(core.chemistry_path_policy_weights, policy_before)
    torch.testing.assert_close(core.evidence_log_scales, scales_before)
    assert response_reward([1, 2], [1, 2], True) == 1
    assert response_reward([2, 1], [1, 2], True) < 1
    assert response_reward([], [1, 2], True) == -1


def test_graph_annotations_require_a_complete_source_sentence():
    row = {"response": "Heat causes expansion. Cooling causes contraction."}
    assert _graph_statements(row) == []
    row["approved_graph_statements"] = [{"statement": "Heat causes expansion.",
                                          "evidence": "Heat causes expansion."}]
    assert _graph_statements(row) == ["Heat causes expansion."]
    row["approved_graph_statements"] = [{"statement": "Heat causes contraction.",
                                          "evidence": "Heat causes expansion."}]
    with pytest.raises(ValueError, match="quoted source"):
        _graph_statements(row)
    quote = "Heat causes expansion."
    row.update(document=quote, approved_graph_statements=[{"statement": "Heat causes expansion.",
                                                          "evidence": quote}])
    assert _graph_statements(row) == ["Heat causes expansion."]


def test_fast_tick_delivers_current_novelty_and_refreshes_next_tick_load():
    from ziwago.organism.integrated import IntegrationConfig
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(dual_hippocampus_enabled=True))
    life = core.life
    life.previous_ca = 0.9
    out = life.present_fast(core, core.get_vec64(3))
    assert life.previous_ca == pytest.approx(sum(float(core.moe_cortex.columns[i].pyr.ca.mean())
                                                for i in out.active_expert_ids) / len(out.active_expert_ids))
    assert float(life.previous_load.max()) > life.cfg.baseline_load
    assert life._last_spike_total == float(out.spike_count_window.sum())
    burst = life._last_hippo.hippo.vta_da_burst
    assert burst > 0
    ctx = core.moe_cortex.columns[out.active_expert_ids[0]]._mod_ctx
    limbic_valence = life._last_limbic.valence
    expected_da = (core.chemistry.s.da_phasic
                   + life.cfg.hippo_novelty_da_gain * burst
                   + life.cfg.limbic_da_valence_gain * limbic_valence)
    assert ctx["da_phasic"] == pytest.approx(expected_da)
    assert life.last_tick["da_phasic"] == pytest.approx(expected_da)


def test_training_rows_from_one_source_reach_actual_rem_matcher():
    org = ZiwagoOrganism.__new__(ZiwagoOrganism)
    org.isomorphism_dreamer = CrossDomainIsomorphismDreamer()
    core = tiny_core()
    org.world_graph = CorticalRelationalWorldGraph(core.encode_text, core.compute_stimulus_vec64,
                                                  core.get_vec64, core.decode_token)
    for line, (topic, answer) in enumerate((
        ("thermal", "Heat causes expansion. Expansion drives motion."),
        ("electrical", "Current causes discharge. Discharge drives emission."),
    ), 1):
        statements = [{"statement": item.removesuffix(".") + ".",
                       "evidence": item.removesuffix(".") + "."}
                      for item in answer.split(". ") if item]
        counts = record_training_graph(org.world_graph,
                                       {"family_id": topic, "source": "fixture", "response": answer,
                                        "approved_graph_statements": statements},
                                       {"path": "fixture.jsonl", "sha256": "a" * 64, "line": line})
        assert counts == {"attempts": 2, "accepted": 2, "quarantined": 0}
    rem = org._rem_dream()
    assert rem["input_edges"] == 4 and rem["graphs_registered"] == 2 and rem["pairs_compared"] == 1
    for edge in org.world_graph.edges:
        edge.status = "quarantined"
    assert org._rem_dream()["pairs_compared"] == 0


def test_chemistry_policy_is_not_a_parallel_token_head():
    core = tiny_core()
    core.dendritic_plateau_readout._ensure_token_col(1)
    core.dendritic_plateau_readout._ensure_token_col(2)
    core.spiking_language_loop.ensure_tokens([1, 2])
    ids, logits, _, _ = core._language_token_distribution(
        core.get_vec64(1), [], 0, use_tdr=False)
    assert ids == core.spiking_language_loop.token_ids
    assert logits.numel() == len(ids)
    assert core.last_chemistry_actuation["direct_token_logit_actuation"] is False
    assert set(core.last_chemistry_actuation["evidence_ledger"]["channels"]) == {
        "mesh_decoder"}

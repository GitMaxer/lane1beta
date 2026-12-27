from types import SimpleNamespace
from contextlib import nullcontext
import math

import torch
import torch.nn.functional as F
import pytest

from test_v19_spiking_language import small_moe, tiny_core
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.cognition.language.tdr import TokenCandidateIndex
from ziwago.cognition.dialogue import ConversationalDialogueState
from ziwago.evaluation.generation_acceptance import accepted_answer, classify_failure
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism_core import ZiwagoOrganism
from tools.probes.p0_generation_harness import (
    _build_generation_diagnostics, _neural_generation_attempted,
    _trace_rows_after_call, run_ablations, run_accepted)
from ziwago_assistant import BasalGangliaActionSelector, ZiwagoBiologicalSNNAssistant


def test_homeostatic_threshold_moves_toward_target_from_silence():
    pool = USNeuronPool(8, USNeuronCfg(stochastic=False), name="homeostasis-test")
    pool.reset_state(1)
    before = float(pool.theta_base.mean())
    zeros = torch.zeros(1, 8)
    for _ in range(50):
        pool.step(zeros, zeros, zeros, i_ext=0.0)
    assert float(pool.theta_base.mean()) < before
    assert float(pool.theta_base.min()) >= pool.cfg.theta - pool.cfg.theta_homeostasis_limit


def test_homeostatic_quantile_uses_pre_reset_voltage():
    cfg = USNeuronCfg(stochastic=False, theta_homeostasis_gain=0.0)
    pool = USNeuronPool(8, cfg, name="pre-reset-homeostasis-test")
    pool.reset_state(1)
    pool.v_s.fill_(-20.0)  # drive every cell over threshold on this step
    theta_before = pool.theta.clone()
    theta_base_before = pool.theta_base.clone()
    zeros = torch.zeros(1, 8)

    out = pool.step(zeros, zeros, zeros, i_ext=0.0)

    assert float(out.s.sum()) == 8.0
    pre_reset_voltage = out.v_s_pre_reset
    torch.testing.assert_close(
        out.v_s, pre_reset_voltage - out.s * (theta_before - cfg.e_l) * 0.5)
    target_voltage = torch.quantile(pre_reset_voltage, 1.0 - cfg.target_spike_rate,
                                    dim=1, keepdim=True)
    target_voltage -= (out.theta_eff - theta_before).detach().mean(dim=1, keepdim=True)
    alpha = 1.0 - math.exp(-cfg.dt / max(cfg.dt, cfg.theta_homeostasis_tau_ms))
    expected_target = theta_base_before + alpha * (target_voltage - theta_base_before)
    # The small Triesch/rate terms remain, but the 10 mV spike reset must not
    # drag the population calibration down with it.
    torch.testing.assert_close(pool.theta_base, expected_target.expand_as(pool.theta_base),
                               atol=0.1, rtol=0.0)


def test_alif_threshold_relaxes_on_its_own_time_constant():
    cfg = USNeuronCfg(
        stochastic=False,
        beta_adapt=0.0,
        tau_adapt=10.0,
        theta_homeostasis_tau_ms=10_000.0,
        theta_homeostasis_gain=0.0,
    )
    pool = USNeuronPool(2, cfg, name="alif-independent-timescale-test")
    pool.reset_state(1)
    pool.theta.fill_(-60.0)
    pool.theta_base.fill_(-40.0)
    zeros = torch.zeros(1, 2)

    pool.step(zeros, zeros, zeros, i_ext=0.0)

    expected_theta = -40.0 + (-60.0 + 40.0) * math.exp(-cfg.dt / cfg.tau_adapt)
    assert torch.allclose(pool.theta, torch.full_like(pool.theta, expected_theta), atol=0.02)
    assert not torch.allclose(pool.theta, pool.theta_base, atol=1.0)


def test_zero_target_spike_fraction_is_rejected_before_ip_division():
    pool = USNeuronPool(2, USNeuronCfg(stochastic=False, target_spike_rate=0.0),
                        name="invalid-homeostatic-target-test")
    pool.reset_state(1)
    zeros = torch.zeros(1, 2)
    with pytest.raises(ValueError, match="target_spike_rate"):
        pool.step(zeros, zeros, zeros, i_ext=0.0)


def test_neuron_pool_requires_explicit_reset_when_batch_size_changes():
    pool = USNeuronPool(2, USNeuronCfg(stochastic=False), name="batch-state-contract-test")
    pool.reset_state(1)
    inputs = torch.zeros(2, 2)

    with pytest.raises(RuntimeError, match="reset_state"):
        pool.step(inputs, inputs, inputs, i_ext=0.0)


def test_adaptive_threshold_below_rest_does_not_depolarize_on_spike_reset():
    cfg = USNeuronCfg(stochastic=False, theta_homeostasis_gain=0.0)
    pool = USNeuronPool(2, cfg, name="below-rest-reset-test")
    pool.reset_state(1)
    pool.theta.fill_(cfg.e_l - 10.0)
    pool.theta_base.fill_(cfg.e_l - 10.0)
    zeros = torch.zeros(1, 2)

    out = pool.step(zeros, zeros, zeros, i_ext=0.0)

    assert float(out.s.sum()) == 2.0
    # The adaptive threshold lies below rest, so a reset to that threshold is
    # required; applying the normal partial-reset formula would jump -70 -> -65.
    torch.testing.assert_close(out.v_s, torch.full_like(out.v_s, cfg.e_l - 10.0))
    assert torch.all(out.v_s <= out.v_s_pre_reset)


def test_homeostatic_threshold_stays_finite_and_bounded_across_input_switches():
    cfg = USNeuronCfg(stochastic=False)
    pool = USNeuronPool(8, cfg, name="switching-homeostasis-test")
    pool.reset_state(1)
    zeros = torch.zeros(1, 8)
    driven_input = torch.full_like(zeros, 2.0)
    observed_spikes = []

    for soma_start in (-20.0, -100.0) * 8:
        pool.v_s.fill_(soma_start)
        pool.refr.zero_()  # isolate threshold adaptation from refractory carry-over
        # A high initial soma potential alone is not a sustained excitatory
        # input: the exact-step membrane update relaxes it toward rest first.
        # Drive the high condition and leave the low condition silent.
        g_ampa = driven_input if soma_start > -50.0 else zeros
        out = pool.step(g_ampa, zeros, zeros, i_ext=0.0)
        observed_spikes.append(float(out.s.sum()))
        lower = cfg.theta - cfg.theta_homeostasis_limit
        upper = cfg.theta + cfg.theta_homeostasis_limit
        assert torch.isfinite(pool.theta).all()
        assert torch.isfinite(pool.theta_base).all()
        assert float(pool.theta_base.min()) >= lower
        assert float(pool.theta_base.max()) <= upper
        # ALIF adds a small transient to theta on a spiking step.
        assert float(pool.theta.min()) >= lower - 0.2
        assert float(pool.theta.max()) <= upper + 0.2

    assert all(observed_spikes[i] > 0.0 for i in range(0, len(observed_spikes), 2))
    assert all(observed_spikes[i] == 0.0 for i in range(1, len(observed_spikes), 2))


def test_acceptance_harness_reads_replaced_generation_trace_list():
    previous = [{"position": -1}]
    current = [{"position": 0, "candidates": 4}]
    core = SimpleNamespace(last_token_evidence_trace=current)

    assert _trace_rows_after_call(core, previous, len(previous)) == current
    assert _trace_rows_after_call(SimpleNamespace(last_token_evidence_trace=previous),
                                 previous, len(previous)) == []
    previous.append({"position": 1})
    assert _trace_rows_after_call(SimpleNamespace(last_token_evidence_trace=previous),
                                 previous, 1) == [{"position": 1}]


def test_predecode_organism_ticks_do_not_count_as_decoder_entry():
    assert not _neural_generation_attempted({
        "generation_route": "predecode_epistemic_clarification",
        "main_beam_entered": False,
    })
    assert _neural_generation_attempted({
        "generation_route": "beam_decoder", "main_beam_entered": True,
    })
    assert not _neural_generation_attempted({
        "generation_route": "world_graph_rendering_fallback",
        "generation_kind": "constrained_graph_rendering",
    })


def test_generation_diagnostics_preserve_selected_beam_source_scores_and_grounding():
    trace = [{"position": 0, "winner": 17, "channels": {"episodic": {"changed_winner": True}}}]
    answer = {
        "generation_route": "postdecode_semantic_sanitizer_clarification",
        "main_beam_entered": True,
        "selected_beam_idx": 1,
        "selected_beam_token_ids": [17, 23],
        "selected_beam_text": "The draft answer.",
        "selected_beam_source": "episodic_candidate",
        "selected_beam_grounding": {"grounded": False, "reason": "low_closure"},
        "vte_beams_evaluated": [
            {"trajectory_idx": 0, "expert_route": "readout_candidate", "son_free_energy_F": 0.4},
            {"trajectory_idx": 1, "expert_route": "episodic_candidate",
             "son_free_energy_F": 0.2, "pre_vte_grounded": False},
        ],
        "response_passport": {
            "grounded": False,
            "grounding": {"grounded": False, "sources": ["memory-record-7"]},
        },
    }
    acceptance_grounding = {"grounded": False, "reasons": ["no_supported_spans"]}

    diagnostics = _build_generation_diagnostics(answer, trace, acceptance_grounding)

    assert diagnostics["selected_beam"] == {
        "index": 1,
        "token_ids": [17, 23],
        "text": "The draft answer.",
        "source": "episodic_candidate",
        "scores": answer["vte_beams_evaluated"][1],
        "grounding": {"grounded": False, "reason": "low_closure"},
    }
    assert diagnostics["selected_beam_fields_available"] == {
        "token_ids": True, "text": True, "source": True, "scores": True, "grounding": True,
    }
    assert diagnostics["decoder_step_trace"] == trace
    assert diagnostics["assistant_grounding"] == answer["response_passport"]["grounding"]
    assert diagnostics["acceptance_grounding"] == acceptance_grounding


def test_generation_diagnostics_does_not_infer_beam_ids_for_predecode_route():
    answer = {
        "generation_route": "predecode_epistemic_clarification",
        "main_beam_entered": False,
        "selected_beam_idx": 0,
        "pure_weight_generated_response": "Could you clarify?",
        "vte_beams_evaluated": [],
    }

    diagnostics = _build_generation_diagnostics(answer, [], {"grounded": False})

    assert diagnostics["selected_beam"] is None
    assert diagnostics["selected_beam_fields_available"] == {
        "token_ids": False, "text": False, "source": False, "scores": False, "grounding": False,
    }


def test_run_accepted_persists_generation_diagnostics_and_trace():
    trace = [{"position": 0, "winner": 17, "candidates": 3, "channels": {}}]
    generated_trace = {"position": 1, "winner": 23, "candidates": 2, "channels": {}}

    class _Loop:
        total_steps = 0
        neural_spike_tokens = 0
        nonzero_feature_tokens = 0

        @staticmethod
        def activity_telemetry():
            return {}

    core = SimpleNamespace(
        evaluation_context=lambda: nullcontext(),
        spiking_language_loop=_Loop(),
        last_token_evidence_trace=trace,
        _last_tdr_report={},
        last_chemistry_actuation={"evidence_ledger": {"channels": {}}},
        _language_abstain_requested=False,
    )
    authority = SimpleNamespace(ground=lambda _prompt, _response: {"grounded": True, "sources": ["test"]})
    answer = {
        "pure_weight_generated_response": "Answer",
        "response_passport": {"grounded": True, "grounding": {"grounded": True}},
        "main_beam_entered": True,
        "main_beam_tokens": 1,
        "selected_beam_idx": 0,
        "vte_beams_evaluated": [{"trajectory_idx": 0, "expert_route": "memory", "son_free_energy_F": 0.1}],
    }

    class _Assistant:
        organism = core
        genesis = SimpleNamespace(authority=authority)

        @staticmethod
        def chat(_prompt, max_tokens):
            assert max_tokens == 4
            core.last_token_evidence_trace.append(generated_trace)
            return answer

    result = run_accepted(_Assistant(), [{"prompt": "Question", "reference": "Answer"}], max_tokens=4)
    diagnostics = result["records"][0]["generation_diagnostics"]

    assert diagnostics["selected_beam"]["source"] == "memory"
    assert diagnostics["selected_beam"]["scores"]["son_free_energy_F"] == 0.1
    assert diagnostics["decoder_step_trace"] == [generated_trace]
    assert diagnostics["acceptance_grounding"]["grounded"] is True


def test_low_ca3_resonance_does_not_block_neural_decoder_or_replace_draft():
    core = tiny_core()
    core._online_dopamine_imprint_from_user = lambda _text: 0
    core.dialogue_state.is_episodic_history_query = lambda _text: False
    core.dialogue_state.is_identity_query = lambda _text: False
    core.dialogue_state.active_domain = "diagnostic"
    core.encode_text = lambda _text: [1]
    core.compute_stimulus_vec64 = lambda _ids: torch.zeros(64)
    core._prepare_language_query = lambda *_args, **_kwargs: (
        torch.ones(64), [], SimpleNamespace(gating_weights=torch.ones(1, 1),
                                            active_expert_names=["expert"]))
    core.dendritic_plateau_readout.compute_cortical_moe_branch_profile = lambda *_args, **_kwargs: {}
    core.role_filler_binder.extract_slot_bindings = lambda _text: {}
    core.role_filler_binder.build_arcuate_token_pointer_map = lambda *_args: {}
    core.last_ca3_top1_resonance = 0.0
    core.last_selected_ca3_pole_indices = []
    core.last_selected_ca3_pole_saliences = []
    core.last_reafferent_stranger_interventions = 0
    core._attempt_endogenous_cortical_think_reformulation = lambda **_kwargs: pytest.fail(
        "The unknown/THINK template must not run in the generation path")
    core._build_response_passport = lambda **_kwargs: {}
    core._record_dialogue_turn = lambda **_kwargs: pytest.fail(
        "Generated text must not be written back as verified knowledge")
    core.son_column.reset_for_new_stimulus = lambda *_args, **_kwargs: None
    core.son_column.evaluate_vte_inner_speech_trajectories = lambda **_kwargs: (
        0, [{"trajectory_idx": 0, "son_free_energy_F": 0.0,
             "son_free_energy_F_raw": 0.0}])
    core.son_column.note_vte_selection = lambda *_args, **_kwargs: None
    core.son_column.total_vte_simulations = 0
    beam_calls = []

    def _fake_beam(**kwargs):
        beam_calls.append(kwargs)
        return [{
            "out_ids": [1], "finished": True, "stopped_by_son": True,
            "dynamic_state": {}, "normalized_score": 0.0,
            "mean_syn_support": 1.0, "finish_reason": "son_eos",
        }]

    core._synthesize_neural_beam_search = _fake_beam
    core.ba44_syntax_bridge.apply_tpj_deictic_perspective_shift = (
        lambda *, clause_ids, **_kwargs: list(clause_ids))
    core.compute_stimulus_vec64 = lambda _ids: torch.ones(64)
    core.load_language_dynamic_state = lambda *_args, **_kwargs: None
    core.decode_tokens = lambda _ids: "neural draft"
    core.evaluate_semantic_pole_closure_and_grounding = lambda **_kwargs: {
        "grounded": False, "semantic_closure_score": 0.0, "reason": "diagnostic_mismatch"}
    core.last_multi_hop_used = False

    result = core.pure_neural_generate_response(
        "What is the mechanism?", max_tokens=4, enable_active_inference=True,
        beam_width=3, branch_factor=2)

    assert result["generation_route"] == "beam_decoder"
    assert result["main_beam_entered"] is True
    assert result["main_beam_tokens"] == 1
    assert result["pure_weight_generated_response"] == "neural draft"
    assert result["generation_verification"]["enforced"] is False
    assert result["anti_repeat_heuristics_enabled"] is False
    assert result["reafferent_stranger_check_enabled"] is False
    assert beam_calls[0]["beam_width"] == 3
    assert beam_calls[0]["branch_factor"] == 2


def test_repeated_neural_winner_is_not_removed_by_external_anti_repeat_filter():
    core = tiny_core()
    core.dendritic_plateau_readout.max_pos = 8
    core.language_conflict_arbitration = True
    core._language_abstain_requested = True
    core.export_language_dynamic_state = lambda **_kwargs: {}
    core.load_language_dynamic_state = lambda *_args, **_kwargs: None
    core._language_token_distribution = lambda *_args, **_kwargs: (
        [8], torch.tensor([0.0]),
        SimpleNamespace(active_expert_names=[], gating_weights=torch.ones(1, 1)),
        torch.zeros(64),
    )
    core.spiking_language_loop.last_spike_nonzero = True
    core._son_firing_rates_from_output = lambda _out: torch.zeros(core.moe_cortex.n_columns)
    core._son_prediction_errors_from_output = lambda _out: torch.zeros(core.moe_cortex.n_columns)
    core.moe_cortex._last_col_spikes = [torch.zeros(1, 32) for _ in range(core.moe_cortex.n_columns)]
    for column in core.moe_cortex.columns:
        column.dendrite.last_somatic_fep_error = 0.0
        column.dendrite.last_apical_fep_error = 0.0
    core.son_column.observe_and_reflect_step = lambda **_kwargs: SimpleNamespace(
        son_motor_stop_triggered=False, son_free_energy_F=0.0)
    core.decode_token = lambda _token_id: " repeated"
    core.get_vec64 = lambda _token_id: torch.zeros(64)

    beams = core._synthesize_neural_beam_search(
        q_vec=torch.zeros(64), l5_vec=torch.zeros(64), max_tokens=3,
        beam_width=1, branch_factor=1)

    assert beams[0]["out_ids"] == [8, 8, 8]
    assert beams[0]["finish_reason"] == "token_budget"


def test_life_action_abstention_is_telemetry_and_chat_still_decodes():
    generated = []

    class _Actions:
        @staticmethod
        def cancel():
            return None

    class _Life:
        actions = _Actions()

        @staticmethod
        def telemetry(_organism):
            return {"state": "awake"}

    class _Organism:
        life = _Life()
        last_cortical_trajectory_trace = []
        spiking_language_loop = SimpleNamespace(last_spike_raster=torch.zeros((0, 1)))
        dendritic_plateau_readout = SimpleNamespace(w_ca3_attractors=torch.zeros((1, 64)))
        moe_cortex = SimpleNamespace(n_columns=1)
        dialogue_state = SimpleNamespace(
            extract_user_name_declaration=lambda _prompt: None,
            is_episodic_history_query=lambda _prompt: False,
            is_user_name_query=lambda _prompt: False)

        @staticmethod
        def encode_text(_text):
            return [1]

        @staticmethod
        def compute_stimulus_vec64(_ids):
            return torch.zeros(64)

        @staticmethod
        def decode_token(_token_id):
            return "x"

        @staticmethod
        def get_vec64(_token_id):
            return torch.zeros(64)

    authority = SimpleNamespace(
        ground=lambda _prompt, _text: {"grounded": False, "semantic_closure_score": 0.0, "sources": []},
        quarantine=[],
    )
    genesis = SimpleNamespace(
        authority=authority,
        version="test",
        evaluation_depth=0,
        counterfactual_simulator=SimpleNamespace(
            is_counterfactual_query=lambda _prompt: True,
            simulate_counterfactual_intervention=lambda **_kwargs: None),
        world_graph=SimpleNamespace(),
        confidence_calibration=SimpleNamespace(estimate=lambda _confidence: {
            "uncertainty": 0.7, "status": "diagnostic"}),
        select_action=lambda _q, _e: {"committed": False, "action": 4},
        generate_response=lambda *_args, **_kwargs: generated.append(True) or {
            "pure_weight_generated_response": "decoder draft",
            "generation_route": "beam_decoder",
            "main_beam_entered": True,
            "main_beam_tokens": 2,
            "response_passport": {},
        },
    )
    assistant = object.__new__(ZiwagoBiologicalSNNAssistant)
    assistant.organism = _Organism()
    assistant.genesis = genesis
    assistant.basal_ganglia = BasalGangliaActionSelector()
    assistant.consciousness_dashboard = SimpleNamespace(
        compute_turn_consciousness_metrics=lambda **_kwargs: {})

    result = assistant.chat("What if a neuron did not fire?", max_tokens=4)

    assert generated == [True]
    assert result["pure_weight_generated_response"] == "decoder draft"
    assert result["special_route_fallback"] == "counterfactual_module_unavailable"
    assert result["generation_gate_bypassed"]["effect"] == "diagnostic_only"
    assert result["basal_ganglia_selected_action"] == assistant.basal_ganglia.ACTION_DIRECT_SYNAPTIC_RESPONSE
    assert result["generation_verification"]["enforced"] is False
    assert authority.quarantine == []


def test_assistant_grounding_verifier_does_not_rewrite_or_quarantine_response():
    authority = SimpleNamespace(
        ground=lambda _prompt, _text: {"grounded": False, "semantic_closure_score": 0.0, "sources": []},
        quarantine=[],
    )
    assistant = object.__new__(ZiwagoBiologicalSNNAssistant)
    assistant.genesis = SimpleNamespace(
        authority=authority,
        version="test",
        evaluation_depth=0,
        confidence_calibration=SimpleNamespace(estimate=lambda _confidence: {
            "uncertainty": 0.7, "status": "diagnostic"}),
    )
    assistant.organism = SimpleNamespace(
        last_cortical_trajectory_trace=[],
        spiking_language_loop=SimpleNamespace(last_spike_raster=torch.zeros((0, 1))),
        moe_cortex=SimpleNamespace(n_columns=1),
        dialogue_state=ConversationalDialogueState(),
    )
    assistant.consciousness_dashboard = SimpleNamespace(
        compute_turn_consciousness_metrics=lambda **_kwargs: {})
    draft = {"pure_weight_generated_response": "unverified decoder draft", "response_passport": {}}

    result = assistant._finalize("Question", draft, 0.0, "DIRECT")

    assert result["pure_weight_generated_response"] == "unverified decoder draft"
    assert result["basal_ganglia_selected_action"] == "DIRECT"
    assert result["grounded"] is False
    assert result["generation_verification"]["enforced"] is False
    assert result["response_passport"]["grounding_enforced"] is False
    assert authority.quarantine == []
    assert assistant.organism.dialogue_state.observed_turn_count == 1
    assert assistant.organism.dialogue_state.observed_turns[0]["record_kind"] == "observed_conversation"
    assert assistant.organism.dialogue_state.episodic_turns == []


def test_user_history_recall_uses_observed_turns_without_authority_verifier():
    verifier_calls = []
    record = {
        "prompt": "Remember this for our conversation",
        "response": "You said the blue notebook belongs to Mira.",
        "source": "user",
        "record_id": "user-history-1",
        "status": "quarantined",
    }
    authority = SimpleNamespace(
        records=[record],
        ground=lambda *_args: verifier_calls.append(True) or {
            "grounded": False, "semantic_closure_score": 0.0, "sources": []},
        quarantine=[],
    )
    organism = SimpleNamespace(
        last_cortical_trajectory_trace=[],
        spiking_language_loop=SimpleNamespace(last_spike_raster=torch.zeros((0, 1))),
        moe_cortex=SimpleNamespace(n_columns=1),
        dialogue_state=SimpleNamespace(
            extract_user_name_declaration=lambda _prompt: None,
            is_episodic_history_query=lambda _prompt: True,
            is_user_name_query=lambda _prompt: False,
            observed_turns=[{
                "turn_id": 9,
                "utterance": "Remember this for our conversation",
                "response": record["response"],
                "route": "chat",
            }],
            synthesize_observed_history_response=lambda _prompt: record["response"]),
        encode_text=lambda _text: [1],
        decode_tokens=lambda _ids: record["response"],
    )
    genesis = SimpleNamespace(
        authority=authority,
        version="test",
        evaluation_depth=0,
        counterfactual_simulator=SimpleNamespace(is_counterfactual_query=lambda _prompt: False),
        confidence_calibration=SimpleNamespace(estimate=lambda _confidence: {
            "uncertainty": 0.0, "status": "diagnostic"}),
        generate_response=lambda *_args, **_kwargs: pytest.fail(
            "history retrieval should not fall through to neural generation"),
    )
    assistant = object.__new__(ZiwagoBiologicalSNNAssistant)
    assistant.organism = organism
    assistant.genesis = genesis
    assistant.basal_ganglia = BasalGangliaActionSelector()
    assistant.consciousness_dashboard = SimpleNamespace(
        compute_turn_consciousness_metrics=lambda **_kwargs: {})

    result = assistant.chat("What did I tell you earlier?")

    assert result["generation_route"] == "assistant_history_recall"
    assert result["pure_weight_generated_response"] == record["response"]
    assert result["grounded"] is False
    assert result["generation_verification"]["sources"][0]["turn_id"] == 9
    assert verifier_calls == []


def test_content_form_composer_is_not_called_as_a_generation_fallback():
    organism = object.__new__(ZiwagoOrganism)
    organism.emergent_ontology = SimpleNamespace(discover_emergent_role_bindings=lambda _prompt: {})
    organism.core_organism = SimpleNamespace(pure_neural_generate_response=lambda *_args, **_kwargs: {
        "pure_weight_generated_response": "neural draft"})
    organism.maybe_fallback_compose = lambda *_args, **_kwargs: pytest.fail(
        "ContentFormComposer is offline-only")

    result = organism.generate_response("Question")

    assert result["pure_weight_generated_response"] == "neural draft"
    assert result["content_form_fallback"] == {
        "enabled": False,
        "fallback_used": False,
        "reason": "removed_from_neural_generation_path",
    }


def test_acceptance_classifies_epistemic_abstention_separately_from_decoder_failure():
    failures = classify_failure(
        accepted=False, grounded=False, generation_attempted=False,
        generation_route="predecode_epistemic_clarification")

    assert failures == ["generation_not_started", "epistemic_predecode_abstention",
                        "grounding_gate"]


def test_acceptance_does_not_assign_eos_failure_to_constrained_surface_route():
    failures = classify_failure(
        accepted=False, grounded=False, generation_attempted=False,
        generation_route="counterfactual_model_surface",
        generation_kind="constrained_model_surface")

    assert failures == ["generation_not_started", "non_neural_response_route",
                        "grounding_gate"]


def test_integrated_action_budget_covers_measured_commit_window():
    assert IntegrationConfig().decision_budget_ms == 64


def test_read_only_rollout_allows_transient_homeostasis_then_restores_it():
    core = tiny_core()
    pool = core.moe_cortex.columns[0].pyr
    before = pool.theta_base.clone()
    zeros = torch.zeros_like(pool.theta_base)
    with core.evaluation_context():
        for _ in range(50):
            pool.step(zeros, zeros, zeros, i_ext=0.0)
        assert not torch.equal(pool.theta_base, before)
    torch.testing.assert_close(pool.theta_base, before)


def test_restore_migrates_p0_neuron_settings_and_reports_them():
    core = tiny_core()
    cfg = core.moe_cortex.columns[0].pyr.cfg
    fields = ("target_spike_rate", "theta_homeostasis_gain", "theta_homeostasis_limit",
              "theta_homeostasis_tau_ms", "background_poisson_hz",
              "background_event_conductance")
    for name in fields:
        del vars(cfg)[name]  # emulate an instance restored from a pre-P0 checkpoint

    report = core.apply_restore_migrations()

    migrated = report["cortical_neuron_config"]["columns"]
    assert len(migrated) == 1 and migrated[0]["column"] == 0
    assert set(migrated[0]["fields"]) == set(fields)
    assert cfg.theta_homeostasis_limit == USNeuronCfg().theta_homeostasis_limit == 32.0
    assert cfg.theta_homeostasis_tau_ms == USNeuronCfg().theta_homeostasis_tau_ms == 1.0
    assert report["cortical_neuron_config"]["weights_changed"] is False


def test_restore_migrates_legacy_firing_target_sign_violations_and_detector_state():
    core = tiny_core()
    column = core.moe_cortex.columns[0]
    column.pyr.cfg.target_spike_rate = 0.06
    core.life.homeostatic.cfg.target_spike_rate = 0.08
    column.w_ff.cfg.decay = 0.9999
    synapse = column.w_ff
    row, col_idx = torch.nonzero(synapse.mask, as_tuple=False)[0].tolist()
    synapse.w_slow[row, col_idx] = -0.2
    synapse.w_fast[row, col_idx] = -0.1
    synapse.si_w_anchor[row, col_idx] = -0.2
    if isinstance(getattr(synapse, "w_epoch0_snapshot", None), torch.Tensor):
        synapse.w_epoch0_snapshot[row, col_idx] = -0.2
    column.pathology_state = None
    del column.pathology_cfg

    report = core.apply_restore_migrations()

    assert column.pyr.cfg.target_spike_rate == pytest.approx(0.03)
    assert core.life.homeostatic.cfg.target_spike_rate == pytest.approx(0.03)
    assert column.w_rec.cfg.decay == pytest.approx(0.999998)
    assert report["synaptic_decay_policy"]["updates"][0]["from"] == pytest.approx(0.9999)
    assert report["synaptic_decay_policy"]["weights_changed"] is False
    assert report["firing_target"]["weights_changed"] is False
    polarity = report["synaptic_polarity"]
    assert polarity["weights_changed"] is True
    assert synapse.w_slow[row, col_idx] >= 0.0
    assert synapse.w_fast[row, col_idx] >= 0.0
    assert synapse.si_w_anchor[row, col_idx] >= 0.0
    torch.testing.assert_close(synapse.target_row_norm,
                               synapse.w_slow.norm(dim=1, keepdim=True).clamp(min=0.25))
    detector = report["pathology_detector_state"]["columns"][0]
    assert detector["state_initialized"] and detector["config_initialized"]


def test_restore_upgrades_pathology_detector_state_and_preserves_counters():
    core = tiny_core()
    column = core.moe_cortex.columns[0]
    column.pathology_state = {
        "schema_version": 1,
        "total_steps": 123,
        "episode_counts": {"firing_silence": 1},
    }

    report = core.apply_restore_migrations()

    assert column.pathology_state["schema_version"] == 2
    assert column.pathology_state["total_steps"] == 123
    assert column.pathology_state["episode_counts"] == {"firing_silence": 1}
    assert column.pathology_state_restore_status == "migrated_schema_v1_to_v2"
    assert report["pathology_detector_state"]["columns"][0]["state_schema_v1_migrated"]


def test_spiking_features_are_normalized_and_zero_remains_zero():
    moe = small_moe()
    loop = SpikingLanguageLoop(moe, collect_telemetry=True)
    activity = torch.zeros(1, loop.mesh_population_size)
    activity[0, ::2] = 1.0
    nonzero = SimpleNamespace(mesh_activity=activity, spike_count_window=activity, tick_id=1)
    features = loop.cortical_features(nonzero)
    pattern = features[:loop.pattern_feature_dim]
    rate_profile = features[loop.pattern_feature_dim:]
    assert float(pattern.norm()) == pytest.approx(1.0)
    assert rate_profile.numel() == loop.temporal_bins
    assert float(rate_profile.sum()) > 0.0
    assert loop.last_raw_spike_norm > 0
    silent_activity = torch.zeros_like(activity)
    silent = SimpleNamespace(mesh_activity=silent_activity,
                             spike_count_window=silent_activity, tick_id=2)
    features = loop.cortical_features(silent)
    assert float(features.norm()) == 0.0
    assert loop.last_feature_norm == 0.0


def test_column_records_chemically_gated_poisson_background():
    moe = small_moe()
    column = moe.columns[0]
    column.reset_state(1)
    column.collect_telemetry = True
    column.pyr.cfg.background_poisson_hz = 1000.0  # λ is explicitly capped at 0.25/tick.
    column.step(torch.ones(1, moe.n_in), torch.zeros(1, moe.neurons_per_column),
                f_mod=0.0, vip_mod=0.0, learn=False)
    assert column.last_background_stats["event_count"] > 0
    assert column.last_background_stats["rate_hz_mean"] > 0
    assert column.last_phase1_stats["background_event_count"] == column.last_background_stats["event_count"]


def test_pool_c_adds_top_episode_continuations_without_exceeding_budget():
    core = tiny_core()
    index = TokenCandidateIndex(core.vsa_encoder)
    scores = {1: 0.1, 2: 0.9, 3: 0.8, 4: 0.7, 5: 0.2}
    proposal = index.propose(torch.zeros(64), [], list(range(8)), budget=4,
                             pool_a=0, pool_b=0, pool_c=3,
                             pool_c_scores=scores, pool_c_prior=1.4)
    assert len(proposal.tokens) <= 4
    assert set(proposal.tokens) == {2, 3, 4}
    assert proposal.report["pool_c_candidates"] == 3
    assert proposal.report["pool_c_selected"] == 3
    assert proposal.report["pool_c_prior"] == 1.4


def test_decoder_ablation_mask_and_failure_classification_are_explicit():
    core = tiny_core()
    ro = core.dendritic_plateau_readout
    ro._ensure_token_col(1)
    ro._ensure_token_col(2)
    core.spiking_language_loop.ensure_tokens([1, 2])
    vector = F.normalize(torch.arange(1, 65).float(), dim=0)
    tokens, logits, _, _ = core._language_token_distribution(
        vector, [], 0, use_tdr=False,
        ablation={"readout_core": True, "readout_swr": True,
                  "readout_bank": True, "spiking": True, "pc": True,
                  "hippo_pool": True, "ba44": True, "chemistry": True},
        capture_channel_norms=True)
    assert tokens == [1, 2]
    assert logits.shape == (2,)
    assert core.last_chemistry_actuation["enabled"] is False
    ledger = core.last_token_evidence_trace[-1]
    channel_stats = ledger["channels"]
    # Only the mesh decoder owns output scores. Other mechanisms are input
    # context and appear in the context ledger, never as parallel logit voices.
    assert set(channel_stats) == {"mesh_decoder"}
    assert ledger["candidate_count"] == 2
    assert ledger["context"]["readout_norm"] == 0.0
    assert ledger["context"]["episodic_norm"] == 0.0
    assert ledger["context"]["tdr_norm"] == 0.0
    assert ledger["context"]["ca3_norm"] == 0.0
    assert all("logit_l2_norm" in channel_stats[name]
               and "logit_rms" in channel_stats[name] for name in channel_stats)
    assert not accepted_answer({"reference": "known answer"}, "known answer", grounded=False)
    assert accepted_answer({"expected_concepts": ["known", "answer"]},
                           "A known answer", grounded=True)
    causes = classify_failure(accepted=False, empty_shortlist=True,
                              eos_stopped=False, zero_features=True,
                              channel_conflict=True, grounded=False)
    assert set(causes) == {"empty_shortlist", "eos_failure", "zero_features",
                           "channel_conflict", "ungrounded_output"}
    deferred = classify_failure(accepted=False, grounded=False, eos_stopped=False,
                                generation_attempted=False, action_deferred=True)
    assert deferred == ["action_deferred"]

    blocked_before_decode = classify_failure(
        accepted=False, grounded=False, eos_stopped=False, generation_attempted=False)
    assert set(blocked_before_decode) == {"generation_not_started", "grounding_gate"}
    assert "eos_failure" not in blocked_before_decode


def test_acceptance_distinguishes_passive_ungrounded_output_from_a_grounding_gate():
    output = classify_failure(
        accepted=False, grounded=False, generation_attempted=True,
        grounding_enforced=False, eos_stopped=True)
    blocked = classify_failure(
        accepted=False, grounded=False, generation_attempted=True,
        grounding_enforced=True, eos_stopped=True)

    assert "ungrounded_output" in output
    assert "grounding_gate" not in output
    assert "grounding_gate" in blocked


def test_ablation_reports_missing_reference_as_unavailable_not_zero_quality():
    class UnavailableCore:
        dendritic_plateau_readout = SimpleNamespace(max_pos=10, tok_to_col={1: 0})
        eos_token_id = 3

        def encode_text(self, _text):
            return [2]  # OOV against the readout vocabulary above.

        def teacher_forced_likelihood(self, *args, **kwargs):
            return {"available": False, "reason": "OOV"}

    result = run_ablations(UnavailableCore(), [{"prompt": "q", "reference": "r"}], 5)
    assert result["table"]["baseline"]["cases_available"] == 0
    assert result["table"]["baseline"]["mean_nll"] is None
    assert result["table"]["baseline"]["top1_accuracy"] is None
    assert result["pool_c_metric"]["available"] is False
    assert result["pool_c_metric"]["metric_passed"] is None


def test_ablation_aggregates_each_condition_under_its_stable_label():
    class AvailableCore:
        dendritic_plateau_readout = SimpleNamespace(max_pos=10, tok_to_col={1: 0, 3: 1})
        eos_token_id = 3

        def encode_text(self, _text):
            return [1]

        def teacher_forced_likelihood(self, _prompt, _reference, **kwargs):
            mask = kwargs["ablation"]
            return {"available": True, "nll_sum": 2.0 + len(mask), "token_count": 2,
                    "mean_nll": 1.0 + len(mask) / 2, "top1_accuracy": 0.5,
                    "top_k_accuracy": 1.0, "candidate_misses": 0,
                    "pool_c_argmax_changes": 0, "pool_c_active_steps": 1,
                    "pool_c_candidate_count": 4, "pool_c_selected_count": 3,
                    "feature_norms": {"spike_mean": 1.0, "l5_mean": 1.0,
                                      "projector_mean": 1.0},
                    "termination": {"available": True, "correct": True}}

    result = run_ablations(AvailableCore(), [{"prompt": "q", "reference": "r"}], 5)
    assert result["table"]["baseline"]["cases_available"] == 1
    assert result["table"]["baseline"]["mean_nll"] == pytest.approx(1.0)
    assert result["table"]["readout_core_off"]["cases_available"] == 1
    assert result["table"]["baseline"]["pool_c_candidate_count"] == 4
    assert result["table"]["baseline"]["pool_c_selected_count"] == 3
    assert result["records"][0]["condition"] == "baseline"
    assert result["records"][0]["ablation_mask"] == {}


def test_ablation_emits_paired_channel_effects_and_prediction_changes():
    class PairedCore:
        dendritic_plateau_readout = SimpleNamespace(max_pos=10, tok_to_col={1: 0, 3: 1})
        eos_token_id = 3

        def encode_text(self, _text):
            return [1]

        def teacher_forced_likelihood(self, _prompt, _reference, **kwargs):
            baseline = not kwargs["ablation"]
            return {"available": True, "nll_sum": 2.0 if baseline else 4.0,
                    "token_count": 2, "mean_nll": 1.0 if baseline else 2.0,
                    "top1_accuracy": 0.5 if baseline else 0.0,
                    "top_k_accuracy": 1.0 if baseline else 0.5,
                    "predicted_token_ids": [1, 3] if baseline else [2, 3],
                    "candidate_misses": 0, "pool_c_argmax_changes": 0,
                    "pool_c_active_steps": 0, "pool_c_candidate_count": 0,
                    "pool_c_selected_count": 0,
                    "feature_norms": {"spike_mean": 1.0, "l5_mean": 1.0,
                                      "projector_mean": 1.0},
                    "channel_logit_telemetry": {
                        "readout": {"steps": 3, "mean_l2_norm": 2.0,
                                    "mean_logit_range": 1.0,
                                    "leave_one_channel_out_winner_change_rate": 0.2}},
                    "termination": {"available": True, "correct": baseline}}

    result = run_ablations(PairedCore(), [{"prompt": "q", "reference": "r"}], 5)
    effect = result["channel_effects"]["readout_core_off"]
    assert effect["paired_cases"] == 1
    assert effect["paired_tokens"] == 2
    assert effect["nll_delta_off_minus_baseline_per_token"] == pytest.approx(1.0)
    assert effect["top1_delta_off_minus_baseline"] == pytest.approx(-0.5)
    assert effect["argmax_changed_fraction"] == pytest.approx(0.5)
    assert result["table"]["baseline"]["channel_logit_telemetry"]["readout"]["mean_l2_norm"] == 2.0

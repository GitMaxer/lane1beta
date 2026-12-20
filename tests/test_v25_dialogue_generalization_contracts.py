from __future__ import annotations

import hashlib
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from ziwago.cognition.dialogue import ConversationalDialogueState
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.content_form import ContentFormComposer, RoleFiller
from ziwago.cortex.genesis_engine import (
    BA10CounterfactualInterventionSimulator,
    CorticalRelationalWorldGraph,
    ThetaGammaSpikingPhaseMultiplexer,
)
from ziwago.cortex.next16_core import CrossDomainIsomorphismDreamer
from ziwago.organism.verified import SourceGroundingAuthority
from ziwago.organism_core import ZiwagoOrganism
from ziwago_assistant import ZiwagoBiologicalSNNAssistant


def _graph():
    def vector(ids):
        value = torch.zeros(64)
        for index, token in enumerate(ids):
            value[(int(token) + index) % 64] += 1
        return F.normalize(value, dim=0)
    return CorticalRelationalWorldGraph(lambda text: list(map(ord, text)), vector)


def _pair_id(pair):
    return hashlib.sha256(
        (pair.source_dataset + "\0" + ",".join(map(str, pair.stimulus_ids))
         + "\0" + ",".join(map(str, pair.response_ids))).encode("utf-8")
    ).hexdigest()[:20]


def test_observed_history_is_recalled_separately_from_grounded_knowledge():
    state = ConversationalDialogueState()
    state.record_observed_turn(
        "Explain dendrites.", "Dendrites integrate synaptic input.", grounded=False,
        evidence_kind="neural_draft", route="beam_decoder")
    assistant = ZiwagoBiologicalSNNAssistant.__new__(ZiwagoBiologicalSNNAssistant)
    assistant.organism = SimpleNamespace(
        dialogue_state=state,
        encode_text=lambda text: list(map(ord, text)),
        decode_tokens=lambda ids: "".join(map(chr, ids)))

    result, check = assistant._observed_history_recall(
        "What did we discuss in our previous turn?", 256)

    assert "Explain dendrites." in result["pure_weight_generated_response"]
    assert "Dendrites integrate synaptic input." in result["pure_weight_generated_response"]
    assert result["generation_route"] == "assistant_history_recall"
    assert result["decoder_executed"] is False
    assert check["grounded"] is False
    assert check["evidence_kind"] == "observed_conversation_history"


def test_observed_turn_updates_ba46_working_context_without_promoting_fact():
    state = ConversationalDialogueState()
    stimulus = F.normalize(torch.arange(1, 65, dtype=torch.float32), dim=0)
    pole = torch.zeros(64)
    pole[3] = 1.0
    state.record_observed_turn(
        "Explain dendrites.", "They integrate input.", grounded=False,
        stimulus_vec64=stimulus, activated_poles=[pole])

    assert state.turn_count == 1
    assert state.active_domain == "neuroscience"
    torch.testing.assert_close(state.dialogue_history_vec64, stimulus)
    torch.testing.assert_close(state.recent_pole_vectors[-1], pole)
    assert state.episodic_turns == []


def test_internal_history_route_does_not_claim_decoder_spikes_or_learned_eos():
    from test_v19_spiking_language import tiny_core

    core = tiny_core()
    core.dialogue_state.record_observed_turn(
        "Explain dendrites.", "They integrate synaptic input.", grounded=False)
    core._online_dopamine_imprint_from_user = lambda *_args: 0
    core._build_response_passport = lambda **_kwargs: {}

    result = core.pure_neural_generate_response(
        "What did we discuss in our previous turn?", max_tokens=16)

    assert result["generation_route"] == "episodic_memory_recall"
    assert result["decoder_executed"] is False
    assert result["physical_metrics_available"] is False
    assert result["ca3_top1_resonance"] is None
    assert result["stopped_naturally_by_son_eos"] is False
    assert result["eos_selected"] is False
    assert "Explain dendrites." in result["pure_weight_generated_response"]
    assert core.dialogue_state.episodic_turns == []


def test_session_reset_clears_observations_and_supersedes_personal_assertions():
    state = ConversationalDialogueState()
    state.user_name = "Alice"
    state.record_observed_turn("q", "a", grounded=False)
    authority = SourceGroundingAuthority(None, None)
    record = authority.add_record("What is my name?", "Your name is Alice.", "user_identity")
    assistant = ZiwagoBiologicalSNNAssistant.__new__(ZiwagoBiologicalSNNAssistant)
    assistant.organism = SimpleNamespace(dialogue_state=state)
    assistant.genesis = SimpleNamespace(authority=authority)

    assistant.reset_session()

    assert not state.observed_turns
    assert state.observed_turn_count == 0
    assert state.user_name is None
    assert record["status"] == "superseded"


def test_identity_parser_distinguishes_self_name_from_mentions_and_third_person():
    assert ConversationalDialogueState.extract_user_name_declaration(
        "Hello, my name is Mary Jane Watson.") == "Mary Jane Watson"
    assert ConversationalDialogueState.extract_user_name_declaration(
        "The character said my name is Bob.") is None
    assert ConversationalDialogueState.extract_user_name_declaration(
        "My name is Alice and I build neural systems.") == "Alice"
    assert ConversationalDialogueState.is_user_name_query("What is my name?")
    assert not ConversationalDialogueState.is_user_name_query("What is his name?")
    assert not ConversationalDialogueState.is_user_name_query("What is the name of the enzyme?")


def test_superseded_identity_is_history_not_current_grounding_evidence():
    authority = SourceGroundingAuthority(None, SimpleNamespace(ground_response=lambda *_: {
        "grounded": False, "semantic_closure_score": 0.0, "disputed_edge_ids": []}))
    alice = authority.add_record("What is my name?", "Your name is Alice.", "user_identity")
    authority.supersede_user_identity_assertions()
    bob = authority.add_record("What is my name?", "Your name is Bob.", "user_identity")

    old = authority.ground("What is my name?", "Your name is Alice.")
    current = authority.ground("What is my name?", "Your name is Bob.")
    assert alice["status"] == "superseded"
    assert bob["status"] == "asserted"
    assert old["grounded"] is False
    assert current["grounded"] is True


def test_user_identity_training_requires_a_pair_admitted_by_core_learning():
    class Ontology:
        def __init__(self):
            self.registered = []
            self.schema_records = []
        def register_training_pair(self, stimulus, response, lr):
            self.registered.append((stimulus, response))
            self.schema_records.append((stimulus, response))
            return {}

    def pair(source, split, stimulus_ids, response_ids):
        return SimpleNamespace(source_dataset=source, split=split,
                               stimulus_ids=stimulus_ids, response_ids=response_ids)

    admitted = pair("train-a", "train", [1, 2], [3, 4])
    heldout = pair("heldout", "test", [5, 6], [7, 8])
    short = pair("short", "train", [9, 10], [11])
    blocked = pair("blocked", "train", [12, 13], [14, 15])
    statuses = [{"pair_id": _pair_id(admitted), "training_status": "fully_trained"},
                {"pair_id": _pair_id(blocked), "training_status": "observed"}]
    core = SimpleNamespace(
        train_wave_with_neuromodulator_reward=lambda *_a, **_kw: {
            "pair_training_statuses": statuses},
        _normalize_training_modules=lambda _modules: frozenset({"dendritic", "spiking"}),
        decode_tokens=lambda ids: "text-" + str(ids[0]),
        role_filler_binder=SimpleNamespace(
            register_emergent_stdp_bindings=lambda _x: None,
            dynamic_stdp_role_map={}))
    organism = ZiwagoOrganism.__new__(ZiwagoOrganism)
    organism.core_organism = core
    organism.emergent_ontology = Ontology()

    result = organism.train_wave_with_neuromodulator_reward(
        [admitted, heldout, short, blocked], training_modules="joint")

    assert organism.emergent_ontology.registered == [("text-1", "text-3")]
    assert result["schema_records_added"] == 1


def test_failed_relation_does_not_intervene_on_global_target_absence():
    graph = _graph()
    graph.add_or_strengthen_edge("alpha", "release", "beta", causal_kind="sufficient")
    graph.add_or_strengthen_edge("delta", "produce", "beta", causal_kind="sufficient")
    simulator = BA10CounterfactualInterventionSimulator()

    result = simulator.simulate_counterfactual_intervention(
        "What happens to beta if alpha fails to release beta?", graph,
        graph.encode_fn, lambda _token: "", lambda _token: torch.zeros(64),
        observed={"delta": True})

    assert result["intervention_result"]["interventions"] == {}
    assert result["intervention_result"]["values"]["beta"] is True
    assert result["intervention_parse_status"] == "unsupported_relation_intervention"
    assert result["uncertain"] is True


def test_intervention_parser_carries_query_conditions_into_propagation():
    graph = _graph()
    graph.add_or_strengthen_edge("alpha", "release", "beta", causal_kind="sufficient",
                                 conditions=("warm",))
    simulator = BA10CounterfactualInterventionSimulator()
    do, conditions, status = simulator._parse_intervention_details(
        "What happens to beta if alpha fails to release beta when warm?", graph)

    assert do == {}
    assert conditions == ("warm",)
    assert status == "unsupported_relation_intervention"
    result = simulator.simulate_counterfactual_intervention(
        "What happens to beta if alpha fails to release beta when warm?", graph,
        graph.encode_fn, lambda _token: "", lambda _token: torch.zeros(64))
    assert result["intervention_result"]["conditions"] == ("warm",)


def test_causal_conflict_uses_equivalent_sufficient_relation_names():
    graph = _graph()
    positive = graph.add_or_strengthen_edge(
        "alpha", "cause", "beta", causal_kind="sufficient", source="positive")
    negative = graph.add_or_strengthen_edge(
        "alpha", "is not sufficient for", "beta", causal_kind="sufficient", source="negative")

    assert positive.edge_id in negative.conflict_ids
    assert negative.edge_id in positive.conflict_ids
    assert not graph._eligible_edges()
    result = graph.ground_response("alpha beta", "Alpha causes beta.")
    assert result["grounded"] is False
    assert set(result["disputed_edge_ids"]) == {positive.edge_id, negative.edge_id}


def test_source_grounding_refuses_a_clause_that_drops_restrictive_conditions():
    graph = SimpleNamespace(ground_response=lambda *_: {
        "grounded": False, "semantic_closure_score": 0.0, "disputed_edge_ids": []})
    authority = SourceGroundingAuthority(None, graph)
    authority.add_record(
        "Does compound alpha reduce pressure?",
        "Compound alpha reduces blood pressure in adults only during supervised treatment.",
        "clinical_source", status="verified")

    weakened = authority.ground(
        "Does compound alpha reduce pressure?",
        "Compound alpha reduces blood pressure in adults.")
    exact = authority.ground(
        "Does compound alpha reduce pressure?",
        "Compound alpha reduces blood pressure in adults only during supervised treatment.")
    assert weakened["grounded"] is False
    assert exact["grounded"] is True


def test_second_hop_rejects_unadmitted_raw_query_vector():
    readout = SimpleNamespace(
        w_ca3_attractors=torch.eye(4)[:2],
        w_ca3_sdr=torch.zeros((2, 8)),
        w_ca3_salience=torch.ones(2),
        sdr_column_usage=torch.ones(8))
    raw_query = F.normalize(torch.tensor([1.0, 1.0, 0.0, 0.0]), dim=0)
    assert ReadoutMath.discover_second_hop_ca3_pole(
        readout, raw_query, torch.zeros(8)) is None


def test_production_analogy_requires_current_source_edge_provenance():
    graph = _graph()
    source_edge = graph.add_or_strengthen_edge("alpha", "cause", "beta",
                                                causal_kind="sufficient", source="source-a")
    target_edge = graph.add_or_strengthen_edge("gamma", "cause", "delta",
                                                causal_kind="sufficient", source="source-b")
    def ledger(edge):
        return {"registered_edge_count": 1, "edge_ledger": [{
            "edge_id": edge.edge_id, "source": edge.source, "status": edge.status,
            "observed_at": edge.observed_at}]}
    dreamer = CrossDomainIsomorphismDreamer()
    dreamer.register_graph("family-a", [{"subject": "alpha", "object": "beta",
                                         "relation": "cause", "causal_kind": "sufficient"}],
                          {"alpha": "agent", "beta": "outcome"}, ledger(source_edge))
    dreamer.register_graph("family-b", [{"subject": "gamma", "object": "delta",
                                         "relation": "cause", "causal_kind": "sufficient"}],
                          {"gamma": "agent", "delta": "outcome"}, ledger(target_edge))
    match = dreamer.match_graphs("family-a", "family-b")
    authority = SourceGroundingAuthority(None, graph)

    accepted = authority.ground_analogy(
        dreamer, "family-a", "family-b", match, current_world_graph=graph)
    graph.add_or_strengthen_edge("alpha", "does not cause", "beta",
                                 causal_kind="sufficient", source="contrary")
    stale = authority.ground_analogy(
        dreamer, "family-a", "family-b", match, current_world_graph=graph)

    assert accepted["grounded"] is True
    assert stale["grounded"] is False


def test_ambiguous_analogy_is_never_rendered_as_unique_mapping():
    render = ZiwagoBiologicalSNNAssistant._render_grounded_analogy
    assert render("source", "target", {"ambiguous": True, "mapping": {"a": "x"}},
                  {"grounded": False}) is None
    assert render("source", "target", {"ambiguous": False, "mapping": {"a": "x"}},
                  {"grounded": False}) is None


def test_content_form_fidelity_gate_is_exact_not_just_textual_closure():
    class CorruptMultiplexer(ThetaGammaSpikingPhaseMultiplexer):
        def encode_roles_into_theta_spike_train(self, role_vectors):
            replaced = dict(role_vectors)
            replaced[role] = wrong
            return super().encode_roles_into_theta_spike_train(replaced)

    mux = CorruptMultiplexer(d_vec=8, n_gamma_slots=1, bins_per_gamma=12)
    composer = ContentFormComposer(d_vec=8, n_gamma_slots=1, bins_per_gamma=12,
                                   enabled=True, multiplexer=mux)
    expected = torch.zeros(8); expected[0] = 1
    wrong = torch.zeros(8); wrong[1] = 1
    role = ContentFormComposer.ROLE_SLOT_NAMES[0]
    filler = RoleFiller(role, "expected", expected, "source")
    result = composer.compose(
        [filler], {role: {"expected": expected, "wrong": wrong}},
        lambda content: content[role])
    assert result["composed"] is False
    assert result["reason"] == "filler_identity_mismatch"
    assert result["content"][role] == "wrong"
    assert result["recovery_fidelity"] == 0.0

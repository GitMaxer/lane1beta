from collections import Counter
from copy import deepcopy
from dataclasses import asdict, fields, replace
import json
import math

import numpy as np
import pytest

import scripts.diagnose_v2_spec as diagnostic
from scripts.diagnose_v2_spec import (ContextMemory, EpisodeContexts, ObservedDecoder, ObservedState,
                                    PointerMemory, binary_auc, causal_state_digest, cosine, distribution,
                                    fit_stop_threshold, observe, paired_word_comparison, pointer_probe,
                                    query_controls, recurrence_probe, recurrent_state_digest, run_anchor_probe,
                                    run_dynamics_probe, run_v201, run_v202, run_v203, score_variants,
                                    state_payload, stop_signal_metrics, top_concepts, winner)
from ziwago.v2_spec.config import Config, NONE
from ziwago.v2_spec.decoder import Decoder, cfg_eos_invalid
from ziwago.v2_spec.memory import Memory, Record
from ziwago.v2_spec.model import FrontierModel
from ziwago.v2_spec.state import State, Token


@pytest.fixture
def model():
    documents = [[Token("Dogs", "dog", "NOUN", "nsubj", 2, "SUBJ"),
                  Token("sing", "sing", "VERB", "root", 0, "PRED"),
                  Token(".", ".", "PUNCT", "punct", 2, "BOUNDARY")],
                 [Token("Birds", "bird", "NOUN", "nsubj", 2, "SUBJ"),
                  Token("sing", "sing", "VERB", "root", 0, "PRED")]]
    result = FrontierModel(Config(automaton="trained", epochs=1, index_backend="exact", max_steps=8))
    result.fit(documents)
    return result


@pytest.mark.parametrize("left,right", [("bank", "fit"), ("bank", "calibration"), ("bank", "dev"),
                                        ("fit", "calibration"), ("fit", "dev"), ("calibration", "dev")])
def test_v208_split_overlap_rejected_before_fitting(monkeypatch, left, right):
    from types import SimpleNamespace
    groups = {name: [[Token(name, name, "NOUN")]] for name in ("bank", "fit", "calibration", "dev")}
    groups[right] = [[replace(groups[left][0][0], lemma="poisoned", role="OBJ")]]
    model = SimpleNamespace(training_documents=groups["bank"])
    monkeypatch.setattr(diagnostic, "prepare_word_readout", lambda *a: pytest.fail("Fit overlapped splits"))
    with pytest.raises(ValueError, match="Exact surface document overlap"):
        diagnostic.run_word_readout_probe(model, groups["fit"], groups["calibration"], groups["dev"])


@pytest.mark.parametrize("split", ["bank", "fit", "calibration", "dev"])
def test_v208_empty_split_rejected_before_model_access(split):
    from types import SimpleNamespace
    groups = {name: [[Token(name, name, "NOUN")]] for name in ("bank", "fit", "calibration", "dev")}
    groups[split] = []
    with pytest.raises(ValueError, match="nonempty"):
        diagnostic.run_word_readout_probe(SimpleNamespace(training_documents=groups["bank"]),
                                          groups["fit"], groups["calibration"], groups["dev"])


@pytest.mark.parametrize("offset,count,message", [(0, 1, "requires dev-offset=272"),
    (208, 64, "requires dev-offset=272"), (271, 1, "requires dev-offset=272"),
    (273, 1, "requires dev-offset=272"), (272, 0, "Require 1 <= dev-count <= 64"),
    (272, 65, "Require 1 <= dev-count <= 64")])
def test_v208_cli_invalid_slice_precedes_io(monkeypatch, capsys, offset, count, message):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid CLI reached IO")
    for name in ("digest", "in_capped_job", "load_cached_corpus", "run_word_readout_probe"):
        monkeypatch.setattr(diagnostic, name, forbidden)
    with pytest.raises(SystemExit) as error:
        diagnostic.main(["--checkpoint", "unused.npz", "--output", "unused.json",
                         "--experiment", "v2.0.8-word-readout", "--dev-offset", str(offset), "--dev-count", str(count)])
    assert error.value.code == 2 and message in capsys.readouterr().err


@pytest.mark.parametrize("bank_count,count", [(127, 1), (129, 64), (128, 1), (128, 64)])
def test_v208_cli_dispatches_reserved_train_and_dev(model, monkeypatch, capsys, bank_count, count):
    train = [[Token(f"train-{i}", f"train-{i}", "NOUN")] for i in range(256)]
    dev = [[Token(f"dev-{i}", f"dev-{i}", "NOUN")] for i in range(336)]
    monkeypatch.setattr(model, "training_documents", train[:bank_count])
    monkeypatch.setattr(model, "fingerprint", lambda: "frozen")
    monkeypatch.setattr(Config, "report", lambda self: {"parameters": asdict(self)})
    monkeypatch.setattr(diagnostic, "in_capped_job", lambda: True)
    monkeypatch.setattr(FrontierModel, "load", lambda *a, **k: model)
    monkeypatch.setattr(diagnostic, "digest", lambda *a: "frozen")
    calls = []

    class Dispatched(Exception):
        pass

    def corpus(**options):
        assert bank_count == 128
        calls.append(options)
        return {"train": train, "dev": dev[:272 + count], "test": object()}, {
            "selected": {"dev": list(range(272 + count))}, "cache_sha256": "frozen"}

    def runner(owner, fit, calibration, documents):
        assert owner is model and fit == train[128:192] and calibration == train[192:256]
        assert documents == dev[272:272 + count]
        raise Dispatched

    monkeypatch.setattr(diagnostic, "load_cached_corpus", corpus)
    monkeypatch.setattr(diagnostic, "run_word_readout_probe", runner)
    with monkeypatch.context() as paths:
        paths.setattr(diagnostic.Path, "is_dir", lambda *a: True)
        paths.setattr(diagnostic.Path, "exists", lambda *a: False)
        paths.setattr(diagnostic.Path, "is_file", lambda *a: False)
        paths.setattr(diagnostic.Path, "rglob", lambda *a: iter(()))
        paths.setattr(diagnostic.Path, "glob", lambda *a: iter(()))
        paths.setattr(diagnostic.Path, "open", lambda *a, **k: pytest.fail("CLI attempted file IO"))
        with pytest.raises(Dispatched if bank_count == 128 else SystemExit):
            diagnostic.main(["--checkpoint", "unused.npz", "--output", "D:/unused/readout.json",
                             "--experiment", "v2.0.8-word-readout", "--dev-offset", "272", "--dev-count", str(count)])
    if bank_count == 128:
        assert calls == [{"train_count": 256, "dev_count": 272 + count, "test_count": 1}]
    else:
        assert not calls and "requires the frozen train128 pilot" in capsys.readouterr().err


def test_v208_cli_requires_resource_cap_before_io(monkeypatch, capsys):
    monkeypatch.setattr(diagnostic, "in_capped_job", lambda: False)
    monkeypatch.setattr(diagnostic, "digest", lambda *a: pytest.fail("Uncapped IO"))
    with pytest.raises(SystemExit):
        diagnostic.main(["--checkpoint", "unused.npz", "--output", "D:/unused/readout.json",
                         "--experiment", "v2.0.8-word-readout", "--dev-offset", "272", "--dev-count", "64"])
    assert "Run under tools/limited_run.py" in capsys.readouterr().err


def test_v208_real_runner_locks_selection_before_dev_and_preserves_frozen_model(model, monkeypatch):
    dogs, sing, punctuation = model.training_documents[0]
    birds = model.training_documents[1][0]
    fit, calibration, dev = [[dogs, sing]], [[birds, sing, punctuation]], [[dogs, punctuation, birds]]
    original_fit, original_prepare, original_observe = diagnostic.fit_word_readout, diagnostic.prepare_word_readout, observe
    prepared, observed, fits = [], [], []

    def fit_head(rows, words, **options):
        assert not observed
        result = original_fit(rows, words, epochs=3, **options)
        fits.append(result)
        return result

    def prepare(*args):
        result = original_prepare(*args)
        assert len(fits) == 3 and not observed
        prepared.append(deepcopy(result["selection"]))
        return result

    def observation(owner, documents, mode, **options):
        assert prepared and documents is dev and mode == "teacher_forcing"
        assert len(fits) == 3 and options["lambda_val"] == 0. and not options["use_depletion_bonus"]
        observed.append(options)
        return original_observe(owner, documents, mode, **options)

    monkeypatch.setattr(diagnostic, "fit_word_readout", fit_head)
    monkeypatch.setattr(diagnostic, "prepare_word_readout", prepare)
    monkeypatch.setattr(diagnostic, "observe", observation)
    monkeypatch.setattr(model, "fit", lambda *a: pytest.fail("Retrained core"))
    before, bank_before = model.fingerprint(), model.memory.fingerprint()
    report = diagnostic.run_word_readout_probe(model, fit, calibration, dev)
    assert report["selection"] == prepared[0] and len(observed) == 5
    assert set(report["runs"]) == {"legacy", "consumed_only", "frequency", "linear", "shuffled"}
    assert all(r["different_shared_states"] == 0 for name, r in report["trajectory_comparison"].items() if name != "legacy")
    assert len(report["dev_replay_rows"]) == len(dev[0]) + 1
    assert report["protocol"]["split_document_counts"] == {"bank": 2, "fit": 1, "calibration": 1, "dev": 1}
    assert not report["protocol"]["primary_SNN_changed"] and not report["protocol"]["test_evaluated"]
    for run in report["autonomous"].values():
        assert run["generation"]["budget"] == 128 and run["generation"]["gold"] == []
        assert run["rows"]
        for row in run["rows"]:
            assert all(value is None for key, value in row.items() if key == "gold" or key.startswith("gold_"))
            assert row["word_readout"]["gold_retrieval_mass"] is row["word_readout"]["gold_readout_mass"] is None
            assert not row["context"]["oracle_support"]
            assert "terminal" not in row and "closure" not in row
    assert model.fingerprint() == before and model.memory.fingerprint() == bank_before
    json.dumps(report, allow_nan=False)


def test_v208_complete_replay_matches_tf_predecessor_reset_on_nested_hard_pop(model, monkeypatch):
    original_advance = diagnostic.ConsumedWordState.advance
    original_predict = model.automaton.predict
    original_retrieve = model.memory.retrieve
    updates = []

    def advance(state, token, **kwargs):
        if token.text == ".":
            State._apply_action(state, "PRED", "PUSH")
            # This replay is specifically testing a hard boundary after a
            # completed child clause. An empty frame is correctly not POP-able.
            state.predicate = "bark"
        result = original_advance(state, token, **kwargs)
        if token.text == ".":
            updates.append(result)
        return result

    monkeypatch.setattr(diagnostic.ConsumedWordState, "advance", advance)
    monkeypatch.setattr(model.automaton, "predict", lambda state, token:
                        ("BOUNDARY", "POP") if token.text == "." else original_predict(state, token))
    from ziwago.v2_spec.state import Valency
    monkeypatch.setattr(Valency, "coverage", lambda *a: 1.)
    monkeypatch.setattr(model.memory, "retrieve", lambda *a, **k: replace(original_retrieve(*a, **k), node=0))
    monkeypatch.setattr(ObservedDecoder, "scores", lambda *a, **k: ({"Dogs": 1.}, {}))
    documents = [[model.training_documents[0][0], model.training_documents[0][2], model.training_documents[1][0]]]
    actual = observe(model, documents, "teacher_forcing", detailed=False, context_policy="uniform",
                     state_policy="consumed_word", capture_readout=True, lambda_val=0., use_depletion_bonus=False)
    replay = diagnostic.collect_word_readout_rows(model, documents)
    assert len(updates) == 2 and all(update["action"] == "POP" and not update["boundary"] for update in updates)
    assert actual["rows"][2]["previous_node"] is replay[2]["previous_node"] is None
    for row, expected in zip(actual["rows"], replay):
        assert row["previous_node"] == expected["previous_node"]
        assert row["word_readout"]["gold_retrieval_mass"] == expected["word_readout"]["gold_retrieval_mass"]
        assert row["causal_state_sha256"] == expected["causal_state_sha256"]


@pytest.mark.parametrize("weight", [.25, 1.])
def test_v208_extreme_head_runtime_and_likelihood_agree_without_fake_floor(model, monkeypatch, weight):
    head = _v208_bank_readout(model.memory, "frequency")
    head["bias"] = [0. if word != "EOS" else -2000. for word in head["words"]]
    state = diagnostic.ConsumedWordState(model)
    base = ContextMemory(model.memory, "uniform").retrieve(state.key())
    base = replace(base, probabilities=({"EOS": .2, "Dogs": .8}, *base.probabilities[1:]))
    monkeypatch.setattr(ContextMemory, "retrieve", lambda *a, **k: base)
    memory = diagnostic.WordReadoutMemory(model.memory, head, weight)
    memory.features = np.concatenate((state.h, state.key()))
    retrieval = memory.retrieve(state.key())
    mass = retrieval.probabilities[0]["EOS"]
    assert mass == (1 - weight) * .2
    assert math.fsum(retrieval.probabilities[0].values()) == pytest.approx(1.)
    row = {"gold": "EOS", "gold_in_train_vocabulary": True,
           "word_readout": {"features": memory.features.tolist(), "gold_retrieval_mass": .2}}
    likelihood = diagnostic.word_readout_likelihood([row], head, weight)["all"]
    assert likelihood["full_nll_is_infinite"] == (mass == 0)
    assert likelihood["in_vocabulary_zero_mass"] == int(mass == 0)
    assert likelihood["full_nll"] == (pytest.approx(-math.log(mass)) if mass else None)


def test_cosine_does_not_call_zero_vector_noise():
    assert cosine(np.zeros(2), np.ones(2)) is None
    assert cosine(np.ones(2), -np.ones(2)) == pytest.approx(-1)
    assert distribution([None]) == {"n": 0}
    with pytest.raises(ValueError, match="Non-finite"):
        distribution([float("nan")])


@pytest.mark.parametrize("mode", ["teacher_forcing", "autonomous"])
@pytest.mark.parametrize("scoring", ["full", "no_auto", "no_depletion", "no_auto_no_depletion"])
def test_observation_preserves_production_results_and_frozen_weights(model, mode, scoring):
    before = model.fingerprint()
    document = model.training_documents[0]
    config = score_variants(model)[scoring].config
    plain = Decoder(model.memory, model.vectors, model.automaton, config, force_exact=True)
    expected = plain.run(document, mode, state=State(model.vectors, model.automaton, model.config),
                         oracle_concept=False, oracle_boundary=True, max_steps=8, trace=True)
    observed = ObservedDecoder(model, document, scoring)
    state = ObservedState(model)
    actual = observed.run(document, mode, state=state, oracle_concept=False, oracle_boundary=True,
                          max_steps=8, trace=True)
    assert actual == expected
    assert model.fingerprint() == before
    assert len(observed.rows) >= actual["steps"]
    assert len(state.measurements) <= actual["steps"]
    for measurement in state.measurements:
        assert measurement["h_norm"] == pytest.approx(1)
        assert 0 < measurement["h_raw_norm"] < 2
        assert measurement["innovation_norm"] == pytest.approx(.2)
    for row in observed.rows:
        assert row["prediction"] == row["same_context_winners"][scoring]
        assert row["effective_lambda_r"] == (model.config.lambda_r if row["route"] == "pointer" else 0)


def test_gold_replay_reconstructs_stored_keys_but_is_labelled_oracle(model):
    report = observe(model, model.training_documents, "teacher_forcing", gold_replay=True)
    assert report["train_key_reconstruction_max_error"] == pytest.approx(0, abs=1e-15)
    assert report["summary"]["steps"] == len(model.memory.records)
    assert {r["termination"] for r in report["documents"]} == {"gold_state_replay"}


def test_same_context_energy_differences_sum_to_full(model):
    state = ObservedState(model)
    decoder = ObservedDecoder(model, model.training_documents[0])
    decoder.run(model.training_documents[0], state=state, trace=False)
    for row in decoder.rows:
        for parts in row["energies"].values():
            if parts["final"] is not None:
                assert sum(parts[name] for name in ("log_p_memory", "auto_delta", "depletion_delta", "eos_delta")) == pytest.approx(parts["final"])


def test_query_component_interventions_are_pure(model):
    state = State(model.vectors, model.automaton)
    state.advance(model.training_documents[0][0], predicted_role="SUBJ")
    before_key = state.key().copy()
    before = model.fingerprint()
    result = query_controls(state, model.memory, "sing")
    assert result["full"]["cos_full"] == pytest.approx(1)
    assert result["no_HRR"]["cos_full"] < 1
    assert result["no_SSM"]["cos_full"] < 1
    np.testing.assert_array_equal(state.key(), before_key)
    assert model.fingerprint() == before


def test_eos_penalty_control_preserves_eligibility_and_length_guard(model):
    state = State(model.vectors, model.automaton)
    variants = score_variants(model)
    assert variants["no_eos_penalties"].config.eos == "soft"
    assert variants["no_eos_penalties"].config.beta_len == model.config.beta_len
    assert winner({"EOS": 5, "Dogs": 4}, state, "EOS", variants["no_eos_penalties"].config) == "Dogs"
    assert winner({"EOS": 5, "Dogs": 4}, state, "EOS", variants["no_eos_control"].config) == "EOS"


def test_truncated_generation_counts_missing_gold_positions(model):
    document = model.training_documents[0]
    result = observe(model, [document], "autonomous", max_steps=1, oracle_boundary=False)
    accuracy = result["summary"]["full_prediction_accuracy"]
    assert accuracy["denominator"] == len(document) + 1
    assert accuracy["missing_predictions"] == len(document)
    assert accuracy["extra_predictions"] == 0
    assert not result["protocol"]["oracle_boundary"]
    assert result["summary"]["same_context_controls"]["full"]["rescued_E_hits"] == 0


def test_special_concept_starves_hrr_without_killing_ssm(model):
    from ziwago.v2_spec.config import NONE

    token = model.training_documents[0][0]
    empty, lexical = ObservedState(model), ObservedState(model)
    empty.advance(token, predicted_role="SUBJ", predicted_concept=NONE)
    lexical.advance(token, predicted_role="SUBJ", predicted_concept=model.vocabulary.concept(token))
    assert "special_concept" in empty.measurements[-1]["significant_blockers"]
    assert np.linalg.norm(empty.B) == 0
    assert np.linalg.norm(empty.h) == pytest.approx(1)
    assert np.linalg.norm(lexical.B) == pytest.approx(1)
    assert lexical.measurements[-1]["significant"]
    assert not lexical.measurements[-1]["significant_blockers"]


def test_generated_candidates_have_no_fabricated_gold_role(model):
    decoder = ObservedDecoder(model, model.training_documents[0])
    decoder.step(State(model.vectors, model.automaton))
    row = decoder.rows[-1]
    assert row["selected_head"]["pi_gold_role"] is None
    assert row["gold_head"]["pi_gold_role"] is not None


def test_winner_applies_real_eos_gate(model):
    state = State(model.vectors, model.automaton)
    scores = {"EOS": 5, "Dogs": 4, "sing": -math.inf}
    assert winner(scores, state, "NONE", model.config) == "Dogs"
    assert winner(scores, state, "NONE", replace(model.config, eos="none")) == "EOS"


@pytest.mark.parametrize("oracle", [False, True])
@pytest.mark.parametrize("lambda_val", [None, 0.0])
@pytest.mark.parametrize("bonus", [False, True])
def test_v201_flags_match_production_and_preserve_state_config(model, oracle, lambda_val, bonus):
    document = model.training_documents[0]
    before = model.fingerprint()
    cfg = replace(model.config, lambda_m=model.config.lambda_m if lambda_val is None else lambda_val,
                  beta_a=model.config.beta_a if bonus else 0.0)
    state = State(model.vectors, model.automaton, model.config)
    expected = Decoder(model.memory, model.vectors, model.automaton, cfg, force_exact=True).run(
        document, state=state, oracle_concept=oracle, trace=False)
    actual = observe(model, [document], "teacher_forcing", detailed=False, use_oracle_concept=oracle,
                     lambda_val=lambda_val, use_depletion_bonus=bonus, concept_log_docs=1)
    assert actual["documents"][0] == {key: expected[key] for key in ("termination", "steps", "counters", "predictions")}
    assert actual["protocol"]["state_config_unchanged"]
    assert set(actual["protocol"]["scorer_changes"]) <= {"lambda_m", "beta_a"}
    assert actual["protocol"]["concept_input"] == ("gold_past_token" if oracle else "memory_vote")
    assert model.fingerprint() == before
    assert actual["rows"][-1]["used_concept"] is None


def test_oracle_consumes_gold_concept_after_prediction_without_query_leak(model, monkeypatch):
    retrieve = model.memory.retrieve

    def none_vote(*args, **kwargs):
        result = retrieve(*args, **kwargs)
        fields = list(result.probabilities)
        fields[2] = {NONE: 1.0}
        return replace(result, probabilities=tuple(fields))

    monkeypatch.setattr(model.memory, "retrieve", none_vote)
    documents = model.training_documents
    common = dict(detailed=False, concept_log_docs=2, lambda_val=0.0, use_depletion_bonus=False)
    baseline = observe(model, documents, "teacher_forcing", use_oracle_concept=False, **common)
    oracle = observe(model, documents, "teacher_forcing", use_oracle_concept=True, **common)
    left = {key: value for key, value in baseline["rows"][0].items() if key != "used_concept"}
    right = {key: value for key, value in oracle["rows"][0].items() if key != "used_concept"}
    assert left == right
    assert all(row["concept_vote"] == NONE for row in oracle["rows"])
    assert all(row["concept"] == row["lexical_concept"] for row in oracle["transitions"])
    assert all(row["B_norm"] == 0 and row["debit"] == 0 for row in baseline["transitions"])
    assert any(row["B_norm"] > 0 and row["debit"] > 0 for row in oracle["transitions"])
    for row in oracle["rows"]:
        if row["gold"] != "EOS":
            assert row["used_concept"] == row["gold_concept"]


def test_bonus_control_removes_only_score_term_and_preserves_guards(model):
    state = State(model.vectors, model.automaton, model.config)
    full = ObservedDecoder(model, model.training_documents[0], detailed=False)
    no_bonus = ObservedDecoder(model, model.training_documents[0], detailed=False, use_depletion_bonus=False)
    no_both = ObservedDecoder(model, model.training_documents[0], detailed=False,
                              use_depletion_bonus=False, lambda_val=0.0)
    assert {key for key, value in asdict(no_bonus.config).items() if value != getattr(model.config, key)} == {"beta_a"}
    result = model.memory.retrieve(state.key(), force_exact=True)
    full_scores, _ = full.scores(state, result)
    bonus_scores, _ = no_bonus.scores(state, result)
    raw_scores, _ = no_both.scores(state, result)
    assert full_scores["Dogs"] - bonus_scores["Dogs"] == pytest.approx(1.0)
    assert full_scores["EOS"] == bonus_scores["EOS"]
    assert raw_scores["Dogs"] == pytest.approx(math.log(result.probabilities[0]["Dogs"]))
    for boundary in ("NONE", "EOS"):
        assert cfg_eos_invalid(state, boundary, full.config) == cfg_eos_invalid(state, boundary, no_both.config)
    fields = list(result.probabilities)
    fields[0] = {"Dogs": .9, "EOS": .1}
    result = replace(result, probabilities=tuple(fields))
    state.a[model.vocabulary.concept(model.training_documents[0][0])] = .1
    state.last_word = "Dogs"
    state.length = model.config.l_max // 2 + 1
    for decoder in (full, no_bonus, no_both):
        scores, flags = decoder.scores(state, result)
        assert flags["loop_guard_hit"] == 1
        assert "BOUNDARY_CANDIDATE" in scores
    state.last_word = ""
    state.length = model.config.l_max
    for decoder in (full, no_bonus, no_both):
        scores, flags = decoder.scores(state, result)
        assert flags["length_guard_hit"] == 1
        assert "BOUNDARY_CANDIDATE" in scores


def test_top3_concepts_are_actual_probabilities_and_logging_is_observational(model):
    state = State(model.vectors, model.automaton, model.config)
    plain = Decoder(model.memory, model.vectors, model.automaton, model.config, force_exact=True)
    expected, _, info = plain.step(state)
    observed = ObservedDecoder(model, model.training_documents[0], detailed=False, log_concepts=True)
    actual, _, _ = observed.step(state)
    assert actual == expected
    row = observed.rows[0]
    for name, probabilities in (("p_E", info["retrieval"].p_e), ("p_final", info["retrieval"].probabilities)):
        top = row["concept_top3"][name]
        assert top == top_concepts(probabilities[2], model.vocabulary)
        assert len(top) == min(3, len(probabilities[2]))
        assert [item["probability"] for item in top] == sorted((item["probability"] for item in top), reverse=True)
        for item in top:
            assert item["probability"] == probabilities[2][item["id"]]
            assert item["label"] == model.vocabulary.concepts[item["id"]]
    assert row["concept_top3"]["p_S"] is None
    result = observe(model, model.training_documents, "teacher_forcing", detailed=False, concept_log_docs=1)
    assert all(("concept_top3" in row) == (row["document"] == 0) for row in result["rows"])


def test_v201_factorial_never_runs_eos_controls_and_counts_all_positions(model, monkeypatch):
    import scripts.diagnose_v2_spec as diagnostic

    def forbid_variants(*args, **kwargs):
        pytest.fail("Focused experiment must not construct legacy EOS interventions")

    monkeypatch.setattr(diagnostic, "score_variants", forbid_variants)
    before = model.fingerprint()
    report = run_v201(model, model.training_documents, concept_log_docs=1)
    assert report["diagnostic_version"] == "2.0.1"
    assert len(report["runs"]) == 8
    for result in report["runs"].values():
        assert result["summary"]["full_prediction_accuracy"]["denominator"] == 7
        assert set(result["protocol"]["scorer_changes"]) <= {"lambda_m", "beta_a"}
        assert all("same_context_winners" not in row for row in result["rows"])
        hits = result["summary"]["word_hits_by_target"]
        assert hits["EOS"]["gold_positions"] == 2
        assert hits["non_EOS"]["gold_positions"] == 5
        assert hits["EOS"]["prediction"] + hits["non_EOS"]["prediction"] == result["summary"]["full_prediction_accuracy"]["correct"]
    rows = [row for row in report["runs"]["memory_full"]["rows"] if row["document"] == 0]
    condition = report["concept_collapse_condition"]
    assert condition["n"] == len(rows)
    assert condition["above_threshold"] == sum(row["concept_NONE_mass"] > .99 for row in rows)
    assert condition["condition_met"] == all(row["concept_NONE_mass"] > .99 for row in rows)
    assert not condition["NONE_mask_applied"]
    assert not condition["temperature_changed"]
    assert model.fingerprint() == before
    for prefix in ("memory", "oracle"):
        assert report["runs"][prefix + "_full"]["transitions"] == report["runs"][prefix + "_no_auto_no_bonus"]["transitions"]


def test_v201_cli_validates_document_budget_before_loading_checkpoint():
    from scripts.diagnose_v2_spec import main

    with pytest.raises(SystemExit, match="2"):
        main(["--checkpoint", "unused.npz", "--output", "unused.json", "--experiment", "v2.0.1",
              "--dev-count", "2", "--concept-log-docs", "10"])


@pytest.mark.parametrize("flag", ["use_oracle_concept", "use_depletion_bonus"])
def test_v201_rejects_nonboolean_flags(model, flag):
    with pytest.raises(ValueError, match=flag):
        observe(model, model.training_documents, "teacher_forcing", detailed=False, **{flag: "False"})


@pytest.fixture
def pointer_bank():
    keys = np.zeros((40, 128))
    keys[:, 0] = 1
    keys[1, 0] = -1
    records = [Record(Token("cue", "cue", "NOUN"), "SUBJ", 0, "NONE", document=0, position=0),
               Record(Token("next", "next", "NOUN"), "OBJ", 1, "NONE", document=0, position=1),
               Record(Token("EOS", "EOS", "X"), "EOS", NONE, "EOS", document=0, position=2)]
    records.extend(Record(Token("cue" if i == 3 else f"word{i}", f"word{i}", "NOUN"),
                          "MOD", i, "NONE", document=i, position=0) for i in range(3, 40))
    return Memory(keys, records, Config(index_backend="exact"))


def test_pointer_bonus_promotes_rank40_before_top32_and_changes_votes(pointer_bank):
    before = pointer_bank.fingerprint()
    baseline, boosted = PointerMemory(pointer_bank, 0), PointerMemory(pointer_bank, 5)
    baseline.source = boosted.source = 0
    query = pointer_bank.keys[0]
    plain = baseline.retrieve(query)
    actual = boosted.retrieve(query)
    assert baseline.query["successor_global_rank"] == boosted.query["successor_global_rank"] == 40
    assert 1 not in plain.indices
    assert actual.indices[0] == 1
    assert not boosted.query["successor_in_global_topk"]
    assert boosted.query["successor_in_selected_topk"]
    assert boosted.query["successor_cosine"] == -1
    assert boosted.query["successor_effective_score"] == 4
    assert actual.similarities[0] == -1
    assert actual.p_e[0]["next"] > 1 - 1e-10
    expected = pointer_bank._episode(actual.indices, actual.similarities + np.where(actual.indices == 1, 5, 0))
    assert actual.p_e == expected
    assert pointer_bank.fingerprint() == before
    assert not actual.indices.flags.writeable and not actual.similarities.flags.writeable


@pytest.mark.parametrize("query_row", [0, 1])
def test_pointer_zero_bonus_preserves_production_and_semantic_router(pointer_bank, query_row):
    proxy = PointerMemory(pointer_bank, 0)
    proxy.source = 0
    previous = int(pointer_bank.S.record_nodes[0])
    query = pointer_bank.keys[query_row]
    actual = proxy.retrieve(query, previous_node=previous)
    expected = pointer_bank.retrieve(query, previous_node=previous, force_exact=True)
    if query_row == 1:
        assert actual.route == "pointer"
    for key in ("prediction", "probabilities", "p_e", "p_s", "route", "node", "entropy", "agreement"):
        assert getattr(actual, key) == getattr(expected, key)
    np.testing.assert_array_equal(actual.indices, expected.indices)
    np.testing.assert_array_equal(actual.similarities, expected.similarities)
    boosted = PointerMemory(pointer_bank, 5)
    boosted.source = 0
    result = boosted.retrieve(query, previous_node=previous)
    assert result.p_s == expected.p_s
    assert (result.route, result.node, result.entropy, result.agreement) == (expected.route, expected.node, expected.entropy, expected.agreement)
    if result.route == "pointer":
        weight = pointer_bank.config.lambda_r
        mixture = tuple({value: (1 - weight) * e.get(value, 0.0) + weight * s.get(value, 0.0)
                         for value in vocabulary}
                        for e, s, vocabulary in zip(result.p_e, result.p_s, pointer_bank.vocabulary))
        assert result.probabilities == pointer_bank._probabilities(mixture)


def test_pointer_successors_never_cross_documents_or_eos(pointer_bank):
    proxy = PointerMemory(pointer_bank, 5)
    assert proxy.successor(None) is None
    assert proxy.successor(0) == 1
    assert proxy.successor(1) == 2
    assert proxy.successor(2) is None
    assert proxy.successor(3) is None
    assert proxy.successor(39) is None
    records = list(pointer_bank.records[:3])
    records[0] = replace(records[0], token=Token(".", ".", "PUNCT"), boundary="BOUNDARY")
    records[1] = replace(records[1], position=2)
    broken = Memory(pointer_bank.keys[:3], records, Config(index_backend="exact"))
    assert PointerMemory(broken, 5).successor(0) is None
    records[1] = replace(records[1], position=1)
    punctuation = Memory(pointer_bank.keys[:3], records, Config(index_backend="exact"))
    assert PointerMemory(punctuation, 5).successor(0) == 1


def test_pointer_anchor_uses_actual_support_and_resets_when_unsupported(pointer_bank):
    proxy = PointerMemory(pointer_bank, 5)
    retrieval = proxy.retrieve(pointer_bank.keys[0])
    assert proxy.select_source("cue", retrieval)["index"] == 0
    reordered = replace(retrieval, indices=np.array([3, 0, 4]))
    assert proxy.select_source("cue", reordered)["index"] == 3
    assert proxy.select_source("next", retrieval) is None
    assert proxy.source is None
    assert proxy.select_source("BOUNDARY_CANDIDATE", retrieval) is None
    assert proxy.select_source(None, retrieval) is None


def test_pointer_observation_with_zero_bonus_matches_original_and_resets_each_document(model):
    common = dict(detailed=False, lambda_val=0.0, use_depletion_bonus=False)
    before = model.fingerprint()
    original = observe(model, model.training_documents, "teacher_forcing", **common)
    actual = observe(model, model.training_documents, "teacher_forcing", pointer_bonus=0, **common)
    assert actual["documents"] == original["documents"]
    assert actual["transitions"] == original["transitions"]
    for row, plain in zip(actual["rows"], original["rows"]):
        assert {key: value for key, value in row.items() if key != "pointer"} == plain
        if row["position"] == 0:
            assert row["pointer"]["previous_source"] is None
            assert row["pointer"]["bonus_applied"] == 0
    assert model.fingerprint() == before


def test_pointer_anchor_never_reads_gold_annotation(model):
    documents = model.training_documents
    false_labels = [replace(token, text="not-the-gold", lemma="different") for token in documents[0]]
    left = ObservedDecoder(model, documents[0], detailed=False, lambda_val=0.0,
                           use_depletion_bonus=False, pointer_bonus=5)
    right = ObservedDecoder(model, false_labels, detailed=False, lambda_val=0.0,
                            use_depletion_bonus=False, pointer_bonus=5)
    a, b = State(model.vectors, model.automaton), State(model.vectors, model.automaton)
    previous_a = previous_b = None
    for token in documents[0]:
        chosen_a, _, info_a = left.step(a, previous_a)
        chosen_b, _, info_b = right.step(b, previous_b)
        assert chosen_a == chosen_b
        assert left.memory.source == right.memory.source
        assert info_a["retrieval"].probabilities == info_b["retrieval"].probabilities
        for state, chosen in ((a, chosen_a), (b, chosen_b)):
            state.advance(token, predicted_role=chosen[1], predicted_concept=chosen[2])
        previous_a, previous_b = info_a["retrieval"].node, info_b["retrieval"].node


def test_pointer_probe_counts_missing_and_irrelevant_successors():
    rows = []
    for position, source, target, rank, match in ((0, None, None, None, False),
            (1, {"index": 1}, {"index": 2}, 150, False),
            (2, None, None, None, False), (3, {"index": 4}, {"index": 5}, 99, True)):
        rows.append({"document": 0, "position": position, "gold": "gold", "prediction": "guess",
                     "pointer": {"previous_source": source, "successor": target, "successor_global_rank": rank,
                                 "successor_in_global_topk": rank <= 32 if rank else None,
                                 "successor_matches_gold": match, "previous_source_matches_teacher": False,
                                 "gold_word_best_global_rank": 99}})
    result = pointer_probe(rows, 3, 32)
    assert result["summary"]["positions"] == 3
    assert result["summary"]["valid_successors"] == 2
    assert result["summary"]["outside_topk"] == 2
    assert result["summary"]["correct_successor_outside_topk"] == 1
    assert result["summary"]["correct_non_EOS_successor_outside_topk"] == 1
    assert result["summary"]["correct_successor_word_absent_from_topk"] == 1
    assert pointer_probe(rows, 2, 32)["summary"]["correct_successor_outside_topk"] == 0
    with pytest.raises(ValueError, match="Not enough"):
        pointer_probe(rows, 4, 32)


def test_v202_reports_failed_condition_and_runs_requested_control_without_promotion(model):
    before = model.fingerprint()
    report = run_v202(model, model.training_documents, probe_positions=3)
    assert report["diagnostic_version"] == "2.0.2"
    assert report["pointer_probe"]["summary"]["positions"] == 3
    assert not report["bonus_condition"]["condition_met"]
    assert report["bonus_condition"]["diagnostic_control_executed"]
    assert not report["bonus_condition"]["production_changed"]
    assert set(report["runs"]) == {"global_no_auto_no_bonus", "pointer_no_auto_no_bonus"}
    assert report["protocol"]["memory_records"] == 7
    assert report["protocol"]["bonus_log_weight"] == 50
    control = report["runs"]["pointer_no_auto_no_bonus"]
    assert control["protocol"]["pointer_bonus"] == 5
    assert control["protocol"]["scorer_changes"] == {"lambda_m": 0.0, "beta_a": 0.0}
    assert any(row["pointer"]["bonus_applied"] == 5 for row in control["rows"])
    assert control["summary"]["full_prediction_accuracy"]["denominator"] == 7
    assert model.fingerprint() == before


def test_pointer_boost_cannot_bypass_eos_eligibility(model):
    decoder = ObservedDecoder(model, model.training_documents[0], detailed=False,
                              lambda_val=0.0, use_depletion_bonus=False, pointer_bonus=5)
    decoder.memory.source = 2
    assert decoder.memory.records[2].token.text == "."
    assert decoder.memory.records[decoder.memory.successor(2)].token.text == "EOS"
    chosen, _, info = decoder.step(State(model.vectors, model.automaton, model.config))
    assert info["retrieval"].prediction[0] == "EOS"
    assert chosen[0] != "EOS"
    assert info["diagnostics"]["invalid_eos_attempt"] == 1


def test_soft_eos_uses_one_explicit_boundary_override_but_hard_mode_does_not(model):
    decoder = ObservedDecoder(model, [], detailed=False, context_policy="markov")
    decoder.memory.history = ["."]
    state = State(model.vectors, model.automaton, model.config)
    state.r = "BOUNDARY"
    state.boundary_pending = True
    chosen, token, info = decoder.step(state)
    assert info["retrieval"].prediction[0] == "EOS"
    assert chosen[0] == "EOS" and token.text == "EOS"
    assert info["diagnostics"]["boundary_eos_override"] == 1
    assert info["diagnostics"]["boundary_eos_override_used"] == 1
    assert info["diagnostics"]["invalid_eos_attempt"] == 0

    hard = replace(model.config, eos="hard")
    assert cfg_eos_invalid(State(model.vectors, model.automaton, hard), "EOS", hard)


@pytest.mark.parametrize("bonus", [-1, float("nan"), float("inf"), True, "5"])
def test_pointer_rejects_invalid_bonus(pointer_bank, bonus):
    with pytest.raises(ValueError, match="pointer_bonus"):
        PointerMemory(pointer_bank, bonus)


@pytest.fixture
def context_bank():
    # Two occurrences in one document, another in a second document, plus
    # deliberately broken adjacency. Keys distinguish successor geometry
    # from both occurrence frequency and the geometry of the anchor itself.
    layout = [
        ("lead", 0, 0, "NONE"), ("cue", 0, 1, "NONE"), ("tail", 0, 2, "NONE"),
        ("near", 0, 3, "NONE"), ("lead", 0, 4, "NONE"), ("cue", 0, 5, "NONE"),
        ("tail", 0, 6, "NONE"), ("far", 0, 7, "NONE"), (".", 0, 8, "BOUNDARY"),
        ("EOS", 0, 9, "EOS"), ("after_eos", 0, 10, "NONE"), ("stop", 0, 11, "EOS"),
        ("after_boundary", 0, 12, "NONE"), ("gap", 0, 14, "NONE"), ("end", 1, 15, "NONE"),
        ("lead", 2, 0, "NONE"), ("cue", 2, 1, "NONE"), ("tail", 2, 2, "NONE"),
        ("near", 2, 3, "NONE"), ("EOS", 2, 4, "EOS"),
        ("Cue", 3, 0, "NONE"), ("cap", 3, 1, "NONE"),
        ("alternate", 4, 0, "NONE"), ("cue", 4, 1, "NONE"), ("other", 4, 2, "NONE"),
    ]
    records = [Record(Token(word, word, "PUNCT" if word == "." else "NOUN"),
                      "MOD", NONE, boundary, document=doc, position=position)
               for word, doc, position, boundary in layout]
    records[16] = replace(records[16], token=Token("cue", "different-lemma", "ADJ"))
    keys = np.zeros((len(records), 128))
    keys[:, 0] = 1
    keys[[2, 6, 7, 17], 0] = -1
    return Memory(keys, records, Config(index_backend="exact"))


def _matching_suffix_records(records, history, order):
    """Independent, window-based oracle; do not reuse the context index."""
    if not 0 < order <= len(history):
        return ()
    matches = []
    for target in range(order, len(records)):
        window = records[target - order:target + 1]
        if [r.token.text for r in window[:-1]] != list(history[-order:]):
            continue
        if all(a.document == b.document and b.position == a.position + 1
               and a.token.text != "EOS" and a.boundary != "EOS"
               for a, b in zip(window, window[1:])):
            matches.append(target)
    return tuple(matches)


def test_context_suffix_index_retains_every_occurrence_and_uses_surfaces(context_bank):
    index = EpisodeContexts(context_bank)
    assert index.candidates(["lead", "cue", "tail"]) == (3, (3, 7, 18))
    assert index.candidates(["ignored", "lead", "cue", "tail"]) == (3, (3, 7, 18))
    assert index.candidates(["missing", "cue", "tail"]) == (2, (3, 7, 18))
    assert index.candidates(["missing", "tail"]) == (1, (3, 7, 18))
    assert index.candidates(["cue"]) == (1, (2, 6, 17, 24))
    assert index.candidates(["Cue"]) == (1, (21,))
    assert index.candidates(["different-lemma"]) == (0, ())
    assert index.candidates([]) == index.candidates(["unseen"]) == (0, ())
    assert index.candidates(["missing", "cue", "tail"], order=3) == (0, ())
    assert index.candidates(["lead", "cue"], order=1) == (1, (2, 6, 17, 24))
    assert all(1 <= len(suffix) <= 3 for suffix in index.contexts)
    for suffix, ids in index.contexts.items():
        assert ids == _matching_suffix_records(context_bank.records, suffix, len(suffix))


def test_context_suffixes_stop_at_eos_boundary_gaps_and_document_edges(context_bank):
    index = EpisodeContexts(context_bank)
    for terminal in ("EOS", "stop", "after_boundary", "gap", "end", "cap", "other"):
        assert index.candidates([terminal]) == (0, ())
    assert index.candidates(["."]) == (1, (9,))
    assert index.candidates(["tail", "far", "."]) == (3, (9,))
    assert index.candidates(["after_eos"]) == (1, (11,))
    assert index.candidates(["near"]) == (1, (4, 19))
    assert ("EOS", "after_eos") not in index.contexts
    assert ("stop", "after_boundary") not in index.contexts
    assert ("after_boundary", "gap") not in index.contexts
    assert ("gap", "end") not in index.contexts


def test_context_uniform_is_occurrence_frequency_and_cosine_uses_successor_keys(context_bank):
    index = EpisodeContexts(context_bank)
    _, ids = index.candidates(["lead", "cue", "tail"])
    query = 7 * context_bank.keys[3]
    uniform = index.probabilities(ids, query, weighted=False)
    assert uniform == pytest.approx({"near": 2 / 3, "far": 1 / 3})
    weighted = index.probabilities(ids, query, weighted=True)
    gamma = context_bank.config.gamma
    assert weighted == pytest.approx({"near": 2 / (2 + math.exp(-2 * gamma)),
                                     "far": math.exp(-2 * gamma) / (2 + math.exp(-2 * gamma))})
    opposite = index.probabilities(ids, -query, weighted=True)
    assert opposite["far"] > .99
    assert weighted["near"] > .99
    assert index.probabilities(ids, -query, weighted=False) == uniform
    assert sum(weighted.values()) == pytest.approx(1)


def test_bigram_ablation_ignores_available_longer_suffix(context_bank):
    for policy in ("cosine", "uniform", "markov", "bigram"):
        memory = ContextMemory(context_bank, policy)
        memory.history = ["lead", "cue"]
        memory.retrieve(context_bank.keys[3])
        if policy == "bigram":
            assert memory.query["order"] == 1
            assert memory.query["candidate_ids"] == [2, 6, 17, 24]
            assert memory.context_probabilities["other"] > .99
        else:
            assert memory.query["order"] == 2
            assert memory.query["candidate_ids"] == [2, 6, 17]
            assert memory.context_probabilities == {"tail": 1.0}
        assert memory.query["weight"] == (1.0 if policy == "markov" else .5)


@pytest.mark.parametrize("policy", ["uniform", "cosine", "bigram", "markov"])
@pytest.mark.parametrize("query_row", [0, 1])
def test_context_word_mixture_preserves_all_other_retrieval_fields_and_banks(pointer_bank, policy, query_row):
    before = pointer_bank.fingerprint()
    previous = int(pointer_bank.S.record_nodes[0])
    query = pointer_bank.keys[query_row]
    expected = pointer_bank.retrieve(query, previous_node=previous, force_exact=True)
    memory = ContextMemory(pointer_bank, policy)
    memory.history = ["cue"]
    actual = memory.retrieve(query, previous_node=previous)
    assert memory.query["candidate_ids"] == [1]
    assert memory.context_probabilities == {"next": 1.0}
    assert actual.route == ("pointer" if query_row == 1 else "global")
    assert actual.p_s is not None
    if query_row == 0:
        assert "next" not in expected.p_e[0]
    weight = 1.0 if policy == "markov" else .5
    words = set(expected.probabilities[0]) | {"next"}
    assert actual.probabilities[0] == pytest.approx({
        word: (1 - weight) * expected.probabilities[0].get(word, 0) + weight * (word == "next")
        for word in words})
    assert sum(actual.probabilities[0].values()) == pytest.approx(1)
    assert actual.probabilities[1:] == expected.probabilities[1:]
    assert actual.prediction[0] == "next"
    assert actual.prediction[1:] == expected.prediction[1:]
    assert actual.prediction == tuple(max(p, key=p.get) for p in actual.probabilities)
    for field in fields(expected):
        if field.name in {"probabilities", "prediction"}:
            continue
        left, right = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
            assert not left.flags.writeable
        else:
            assert left == right, field.name
    assert pointer_bank.fingerprint() == before


@pytest.mark.parametrize("policy", ["uniform", "cosine", "bigram"])
@pytest.mark.parametrize("history", [[], ["not-in-training"]])
def test_context_no_match_returns_the_exact_original_retrieval(pointer_bank, monkeypatch, policy, history):
    previous = int(pointer_bank.S.record_nodes[0])
    query = pointer_bank.keys[1]
    expected = pointer_bank.retrieve(query, previous_node=previous, use_semantic=True, force_exact=True)
    calls = []

    def retrieve(key, previous_node=None, use_semantic=None, force_exact=False):
        np.testing.assert_array_equal(key, query)
        calls.append((previous_node, use_semantic, force_exact))
        return expected

    monkeypatch.setattr(pointer_bank, "retrieve", retrieve)
    memory = ContextMemory(pointer_bank, policy)
    memory.history = history
    assert memory.retrieve(query, previous_node=previous, use_semantic=True) is expected
    assert calls == [(previous, True, True)]
    assert memory.context_probabilities == {}
    assert memory.query["order"] == memory.query["candidate_count"] == 0
    assert memory.query["weight"] == 0
    assert memory.query["global_fallback"]
    assert memory.query["raw_prediction"] is None


@pytest.mark.parametrize("history", [[], ["unseen"], ["lead", "cue", "tail"]])
def test_markov_is_pure_frequency_with_global_unigram_backoff(context_bank, history):
    index = EpisodeContexts(context_bank)
    order, ids = index.candidates(history)
    ids = ids or tuple(range(len(context_bank.records)))
    counts = Counter(context_bank.records[i].token.text for i in ids)
    expected = {word: count / len(ids) for word, count in counts.items()}
    memory = ContextMemory(context_bank, "markov", index)
    memory.history = history
    for query in (context_bank.keys[3], -context_bank.keys[3]):
        result = memory.retrieve(query)
        positive = {word: p for word, p in result.probabilities[0].items() if p > 0}
        assert positive == pytest.approx(expected)
        assert memory.query["order"] == order
        assert memory.query["candidate_ids"] == list(ids)
        assert memory.query["weight"] == 1
        assert memory.query["raw_prediction"] == min(counts, key=lambda w: (-counts[w], repr(w)))
        assert result.prediction[0] == memory.query["raw_prediction"]
        assert memory.query["global_fallback"] == (order == 0)


@pytest.mark.parametrize("policy", ["unknown", "", "COSINE", None])
def test_context_memory_rejects_unknown_policy(pointer_bank, policy):
    with pytest.raises(ValueError, match="Unknown context policy"):
        ContextMemory(pointer_bank, policy)


@pytest.mark.parametrize("options", [{"detailed": True}, {"scoring": "no_auto"}, {"pointer_bonus": 0.0}])
def test_context_decoder_rejects_incompatible_options(model, options):
    kwargs = {"detailed": False, "context_policy": "cosine", **options}
    with pytest.raises(ValueError, match="Context diagnostic requires"):
        ObservedDecoder(model, model.training_documents[0], **kwargs)
    with pytest.raises(ValueError, match="Unknown context policy"):
        ObservedDecoder(model, model.training_documents[0], detailed=False, context_policy="unknown")


def test_context_teacher_anchor_is_consumed_word_not_prediction_or_future_gold(model, monkeypatch):
    retrieve = model.memory.retrieve

    def controlled_words(*args, **kwargs):
        result = retrieve(*args, **kwargs)
        probabilities = ({"Dogs": .6, "Birds": .4}, *result.probabilities[1:])
        return replace(result, probabilities=probabilities,
                       prediction=tuple(max(p, key=p.get) for p in probabilities))

    monkeypatch.setattr(model.memory, "retrieve", controlled_words)
    birds, sing = model.training_documents[1]
    dogs, _, punctuation = model.training_documents[0]
    left_doc = [birds, sing, punctuation]
    right_doc = [birds, replace(dogs, role="OBJ", deprel="obj"),
                 Token("unseen-future", "unseen-future", "ADJ", role="MOD")]
    common = dict(detailed=False, context_policy="cosine", lambda_val=0.0, use_depletion_bonus=False)
    decoders = [ObservedDecoder(model, doc, **common) for doc in (left_doc, right_doc)]
    states = [State(model.vectors, model.automaton, model.config) for _ in decoders]
    previous = [None, None]
    for position in range(3):
        outputs = [decoder.step(state, node) for decoder, state, node in zip(decoders, states, previous)]
        if position < 2:
            assert outputs[0][0] == outputs[1][0]
            assert outputs[0][2]["scores"] == outputs[1][2]["scores"]
            assert outputs[0][2]["retrieval"].probabilities == outputs[1][2]["retrieval"].probabilities
            np.testing.assert_array_equal(states[0].key(), states[1].key())
        if position == 0:
            assert outputs[0][0][0] == "Dogs" != birds.text
        if position == 1:
            for decoder in decoders:
                assert decoder.memory.query["history"] == ["Birds"]
                assert decoder.memory.query["candidate_ids"] == [5]
            assert outputs[0][0][0] == "sing"
        if position == 2:
            assert decoders[0].memory.query["history"] == ["Birds", "sing"]
            assert decoders[1].memory.query["history"] == ["Birds", "Dogs"]
            assert decoders[0].memory.query["candidate_ids"] == [6]
            assert decoders[1].memory.query["candidate_ids"] == [1]
            assert outputs[0][2]["retrieval"].probabilities[0] != outputs[1][2]["retrieval"].probabilities[0]
            break
        for i, (state, doc, (chosen, _, info)) in enumerate(zip(states, (left_doc, right_doc), outputs)):
            state.advance(doc[position], predicted_role=chosen[1], predicted_concept=chosen[2], boundary=False)
            state.last_word = doc[position].text
            previous[i] = info["retrieval"].node


@pytest.mark.parametrize("policy", ["uniform", "cosine", "bigram", "markov"])
def test_context_autonomous_history_cannot_read_annotations_or_teacher_words(model, policy):
    original = model.training_documents[0]
    unrelated = [Token(".", ".", "PUNCT", role="BOUNDARY"),
                 Token("never-seen", "invented", "ADJ", "amod", 0, "OBJ")]
    common = dict(detailed=False, context_policy=policy, lambda_val=0.0,
                  use_depletion_bonus=False, oracle_boundary=False, max_steps=5)
    before = model.fingerprint()
    left = observe(model, [original], "autonomous", **common)
    right = observe(model, [unrelated], "autonomous", **common)
    assert left["transitions"] == right["transitions"]
    for name in ("predictions", "steps", "termination"):
        assert left["documents"][0][name] == right["documents"][0][name]
    assert len(left["rows"]) == len(right["rows"])
    predictions = [row[0] for row in left["documents"][0]["predictions"]]
    for a, b in zip(left["rows"], right["rows"]):
        for name in ("prediction", "top3", "state", "depth", "length", "n_r", "node", "route",
                     "concept_vote", "boundary_vote", "eos_blocked", "B_norm", "h_norm"):
            assert a[name] == b[name], name
        assert {k: v for k, v in a["context"].items() if k != "oracle_support"} == {
            k: v for k, v in b["context"].items() if k != "oracle_support"}
        position = a["position"]
        assert a["context"]["history"] == predictions[max(0, position - 3):position]
    assert model.fingerprint() == before


@pytest.mark.parametrize("policy", ["uniform", "cosine", "bigram", "markov"])
def test_context_history_resets_for_each_document(model, policy):
    document = model.training_documents[0]
    result = observe(model, [document, document], "teacher_forcing", detailed=False,
                     context_policy=policy, lambda_val=0.0, use_depletion_bonus=False)
    grouped = [[r for r in result["rows"] if r["document"] == doc] for doc in (0, 1)]
    assert len(grouped[0]) == len(grouped[1]) == len(document) + 1
    assert result["documents"][0]["predictions"] == result["documents"][1]["predictions"]
    for left, right in zip(*grouped):
        assert {k: v for k, v in left.items() if k != "document"} == {
            k: v for k, v in right.items() if k != "document"}
        assert left["context"]["history"] == [t.text for t in document[max(0, left["position"] - 3):left["position"]]]
    assert grouped[1][0]["context"]["history"] == []
    assert grouped[1][0]["context"]["order"] == 0


def test_context_word_intervention_has_a_real_choice_effect_without_changing_tf_state(model, monkeypatch):
    retrieve = model.memory.retrieve
    advance = ObservedState.advance
    snapshots = []

    def record_state(state, token, **kwargs):
        update = advance(state, token, **kwargs)
        arrays = [getattr(state, name).copy() for name in ("h", "B", "l", "a", "S")]
        arrays.append(state.key().copy())
        structural = (state.r, state.p, state.predicate, state.length, state.absolute_pos,
                      state.boundary_pending, state.last_action, dict(state.role_depletion), state.filled.copy())
        snapshots.append((arrays, structural))
        return update

    monkeypatch.setattr(ObservedState, "advance", record_state)

    def controlled_words(*args, **kwargs):
        result = retrieve(*args, **kwargs)
        probabilities = ({"Dogs": .6, "Birds": .4}, *result.probabilities[1:])
        return replace(result, probabilities=probabilities,
                       prediction=tuple(max(p, key=p.get) for p in probabilities))

    monkeypatch.setattr(model.memory, "retrieve", controlled_words)
    before = model.fingerprint()
    common = dict(detailed=False, lambda_val=0.0, use_depletion_bonus=False)
    baseline = observe(model, model.training_documents, "teacher_forcing", **common)
    baseline_states = list(snapshots)
    snapshots.clear()
    candidate = observe(model, model.training_documents, "teacher_forcing", context_policy="cosine", **common)
    assert candidate["transitions"] == baseline["transitions"]
    assert len(snapshots) == len(baseline_states) == sum(map(len, model.training_documents))
    for (actual_arrays, actual_structure), (expected_arrays, expected_structure) in zip(snapshots, baseline_states):
        assert actual_structure == expected_structure
        for actual, expected in zip(actual_arrays, expected_arrays):
            np.testing.assert_array_equal(actual, expected)
    flips = [(a, b) for a, b in zip(baseline["rows"], candidate["rows"]) if a["prediction"] != b["prediction"]]
    assert any(a["prediction"] == "Dogs" and b["prediction"] == "sing" for a, b in flips)
    assert candidate["summary"]["full_prediction_accuracy"]["correct"] > baseline["summary"]["full_prediction_accuracy"]["correct"]
    for a, b in zip(baseline["rows"], candidate["rows"]):
        for name in ("state", "depth", "length", "n_r", "B_norm", "h_norm", "concept_vote", "boundary_vote", "used_concept"):
            assert a[name] == b[name], name
    control = observe(model, model.training_documents, "teacher_forcing", context_policy=None, **common)
    assert control["documents"] == baseline["documents"]
    assert model.fingerprint() == before


@pytest.mark.parametrize("policy", ["uniform", "cosine", "bigram", "markov"])
def test_context_eos_boost_keeps_eligibility_and_nested_stack_exclusion(model, policy):
    for depth in (0, 1):
        decoder = ObservedDecoder(model, model.training_documents[0], detailed=False,
                                  context_policy=policy, lambda_val=0.0, use_depletion_bonus=False)
        decoder.memory.history = ["."]
        state = State(model.vectors, model.automaton, model.config)
        state.p = depth
        chosen, _, info = decoder.step(state)
        result = info["retrieval"]
        assert result.prediction[0] == "EOS"
        assert result.probabilities[0]["EOS"] >= .5
        assert chosen is None or chosen[0] != "EOS"
        # Marginal EOS can win retrieval without being visited as a scored
        # joint candidate. An open stack must score EOS out before that gate.
        attempted = info["diagnostics"]["invalid_eos_attempt"]
        assert attempted in {0, 1}
        assert decoder.rows[0]["eos_blocked"]
        assert cfg_eos_invalid(state, "EOS", decoder.config)
        if depth:
            assert info["scores"]["EOS"] == -math.inf
            assert attempted == 0
        assert {k for k, v in asdict(decoder.config).items() if v != getattr(model.config, k)} <= {"lambda_m", "beta_a"}


def test_context_mixture_does_not_disable_loop_or_length_guards(model):
    decoder = ObservedDecoder(model, model.training_documents[0], detailed=False,
                              context_policy="cosine", lambda_val=0.0, use_depletion_bonus=False)
    decoder.memory.history = ["Birds"]
    state = State(model.vectors, model.automaton, model.config)
    state.last_word = "sing"
    state.a[model.vocabulary.concept(model.training_documents[1][1])] = .1
    state.length = model.config.l_max // 2 + 1
    retrieval = decoder.memory.retrieve(state.key())
    assert retrieval.prediction[0] == "sing"
    scores, flags = decoder.scores(state, retrieval)
    assert flags["loop_guard_hit"] == 1
    assert "BOUNDARY_CANDIDATE" in scores
    state.last_word = ""
    state.length = model.config.l_max
    scores, flags = decoder.scores(state, retrieval)
    assert flags["length_guard_hit"] == 1
    assert "BOUNDARY_CANDIDATE" in scores


def test_anchor_probe_labels_support_from_actual_candidate_records(model):
    before = model.fingerprint()
    report = run_anchor_probe(model, model.training_documents)
    assert report["diagnostic_version"] == "2.0.3-anchor-probe"
    assert not report["protocol"]["test_evaluated"]
    assert report["protocol"]["EOS"] == "unchanged"
    samples = report["anchor_probe"]["rows"]
    baseline = report["runs"]["baseline"]["rows"]
    assert len(samples) == len(baseline) == len(model.memory.records)
    previous = None
    for sample, row in zip(samples, baseline):
        doc, position = sample["document"], sample["position"]
        document = model.training_documents[doc]
        history = [token.text for token in document[:position]]
        if position == 0:
            previous = None
        assert sample["last_consumed"] == (history[-1] if history else None)
        assert sample["gold"] == row["gold"]
        expected = {f"consumed_suffix_{order}": _matching_suffix_records(model.memory.records, history, order)
                    for order in (1, 2, 3)}
        expected["predicted_word_all"] = _matching_suffix_records(
            model.memory.records, [previous["prediction"]], 1) if previous else ()
        expected["consumed_word_previous_topk"] = tuple(
            i for i in _matching_suffix_records(model.memory.records, history, 1)
            if previous and i - 1 in previous["pointer"]["global_topk"])
        assert set(sample["pools"]) == set(expected)
        for name, ids in expected.items():
            pool = sample["pools"][name]
            assert set(pool["candidate_ids"]) == set(ids)
            assert pool["count"] == len(ids)
            words = Counter(model.memory.records[i].token.text for i in ids)
            assert pool["distinct_words"] == len(words)
            assert pool["oracle_support"] == (sample["gold"] in words)
            assert pool["oracle_correct_records_outside_topk"] == sum(
                model.memory.records[i].token.text == sample["gold"] and i not in row["pointer"]["global_topk"]
                for i in ids)
            if ids:
                assert pool["uniform_prediction"] == max(words, key=words.get)
                assert pool["weighted_prediction"] in words
                assert pool["entropy"] == pytest.approx(-sum(n / len(ids) * math.log(n / len(ids)) for n in words.values()))
            else:
                assert pool["uniform_prediction"] is pool["weighted_prediction"] is None
        previous = row
    for name, summary in report["anchor_probe"]["summary"].items():
        pools = [s["pools"][name] for s in samples]
        assert summary["positions"] == len(samples)
        assert summary["covered_positions"] == sum(p["count"] > 0 for p in pools)
        assert summary["oracle_support_positions"] == sum(p["oracle_support"] for p in pools)
        assert summary["uniform_correct"] == sum(p["uniform_prediction"] == s["gold"] for p, s in zip(pools, samples))
    assert report["anchor_probe"]["summary"]["consumed_suffix_1"]["oracle_support_positions"] > 0
    assert model.fingerprint() == before


def test_v203_tiny_full_runner_preserves_state_and_matches_raw_surface_markov(model, monkeypatch):
    import scripts.diagnose_v2_spec as diagnostic

    def forbidden(*args, **kwargs):
        pytest.fail("The frozen context experiment must not retrain v2 or construct EOS interventions")

    monkeypatch.setattr(diagnostic, "score_variants", forbidden)
    monkeypatch.setattr(model, "fit", forbidden)
    before = model.fingerprint()
    documents = model.training_documents
    report = run_v203(model, documents)
    assert report["diagnostic_version"] == "2.0.3"
    assert report["protocol"]["not_acceptance"]
    assert not report["protocol"]["test_evaluated"]
    assert not report["protocol"]["production_changed"]
    assert set(report["runs"]) == {"global", "context_cosine", "context_uniform", "bigram_cosine", "markov_gated"}
    baseline = report["runs"]["global"]
    expected_positions = sum(len(doc) + 1 for doc in documents)
    for name, run in report["runs"].items():
        assert len(run["rows"]) == expected_positions
        assert run["transitions"] == baseline["transitions"]
        assert run["summary"]["full_prediction_accuracy"]["denominator"] == expected_positions
        assert run["protocol"]["scorer_changes"] == {"lambda_m": 0.0, "beta_a": 0.0}
        assert math.isfinite(run["instrumented_seconds"]) and run["instrumented_seconds"] >= 0
        if name != "global":
            assert run["paired_vs_global"] == paired_word_comparison(baseline, run, documents)
    raw = [step for trace in report["surface_markov_ungated"]["traces"] for step in trace["steps"]]
    gated = report["runs"]["markov_gated"]["rows"]
    assert len(raw) == len(gated) == expected_positions
    for step, row in zip(raw, gated):
        assert row["context"]["raw_prediction"] == step["prediction"][0]
        assert row["context"]["order"] == step["order"]
        assert row["context"]["history"] == [
            t.text for t in documents[row["document"]][max(0, row["position"] - 3):row["position"]]]
    assert any(r["context"]["raw_prediction"] == "EOS" and r["prediction"] != "EOS" for r in gated)
    assert model.fingerprint() == before


def test_v203_reports_eos_only_markov_support_without_aborting_or_relaxing_the_gate(model):
    dogs, _, punctuation = model.training_documents[0]
    documents = [[punctuation, dogs]]
    report = run_v203(model, documents)
    baseline = report["runs"]["global"]
    gated = report["runs"]["markov_gated"]
    assert gated["documents"][0]["termination"] == "no_candidates"
    assert gated["documents"][0]["steps"] == 1
    assert gated["summary"]["full_prediction_accuracy"]["missing_predictions"] == 2
    assert gated["transitions"] == baseline["transitions"][:1]
    comparison = gated["state_comparison"]
    assert comparison["equal_shared_states"] == 2
    assert comparison["baseline_only_positions"] == [[0, 2]]
    assert comparison["candidate_only_positions"] == []
    stopped = gated["rows"][-1]
    assert stopped["context"]["history"] == ["."]
    assert stopped["context"]["raw_prediction"] == "EOS"
    assert stopped["eos_blocked"]
    assert stopped["prediction"] is None
    assert gated["protocol"]["scorer_changes"] == {"lambda_m": 0.0, "beta_a": 0.0}


def test_paired_word_statistics_pair_documents_include_eos_and_ignore_unlabelled_rows():
    documents = [[], [Token("one", "one", "NOUN")], [Token("x", "x", "NOUN")] * 3]

    def row(doc, gold, prediction):
        return {"document": doc, "gold": gold, "prediction": prediction}

    reference = {"rows": [row(0, "EOS", "EOS"), row(1, "one", "wrong"), row(1, "EOS", "wrong"),
                          row(2, "x", "x"), row(2, "x", "wrong"), row(2, "x", "x"), row(2, "EOS", "wrong")]}
    candidate = {"rows": [row(2, "x", "x"), row(1, "EOS", "EOS"), row(1, "one", "one"),
                          row(2, "x", "wrong"), row(2, "x", "x"), row(2, "EOS", "wrong"),
                          row(0, None, None)]}
    result = paired_word_comparison(reference, candidate, documents, seed=19)
    assert result["delta_correct"] == 1
    assert result["delta_Acc_w"] == pytest.approx(1 / 7)
    assert result["documents_improved"] == result["documents_worsened"] == 1
    assert result["bootstrap_samples"] == 10000
    assert result["bootstrap_seed"] == 19
    assert result["paired_document_bootstrap_95"] == pytest.approx([-1, 1])
    assert paired_word_comparison(reference, candidate, documents, seed=19) == result
    assert paired_word_comparison(reference, {"rows": list(reversed(candidate["rows"]))}, documents, seed=19) == result
    identical = paired_word_comparison(reference, reference, documents)
    assert identical["delta_correct"] == identical["delta_Acc_w"] == 0
    assert identical["paired_document_bootstrap_95"] == [0.0, 0.0]
    assert identical["documents_improved"] == identical["documents_worsened"] == 0


@pytest.mark.parametrize("name", ["h", "B", "S", "l", "a"])
def test_causal_digest_detects_equal_norm_coordinate_changes(model, name):
    state = State(model.vectors, model.automaton, model.config)
    vector = getattr(state, name).reshape(-1)
    vector[:] = 2
    vector[0] = 3
    before = causal_state_digest(state)
    snapshot = state.snapshot()
    magnitude = np.linalg.norm(vector)
    vector[0], vector[1] = vector[1], vector[0]
    assert np.linalg.norm(vector) == magnitude
    assert state.snapshot() == snapshot
    assert causal_state_digest(state) != before


@pytest.mark.parametrize("part", ["frame", "surface_words", "last_word", "counters"])
def test_causal_digest_covers_hidden_frame_and_history_state(model, part):
    state = State(model.vectors, model.automaton, model.config)
    state._apply_action("REL", "PUSH")
    before = causal_state_digest(state)
    if part == "frame":
        state._frames[0]["B"][0] += 1
    elif part == "surface_words":
        state.surface_words.append("consumed")
    elif part == "last_word":
        state.last_word = "consumed"
    else:
        state.counters["probe"] += 1
    assert causal_state_digest(state) != before


@pytest.mark.parametrize("policy,history,weight,fallback", [
    ("cosine", ["Birds"], .5, None),
    ("uniform", ["Birds"], .5, None),
    ("bigram", ["Birds"], .5, None),
    ("cosine", ["unseen"], 0.0, "original_E_S"),
    ("markov", ["Birds"], 1.0, None),
    ("markov", [], 1.0, "unigram"),
])
def test_context_telemetry_separates_word_and_auxiliary_semantic_weights(model, monkeypatch, policy, history, weight, fallback):
    retrieve = model.memory.retrieve

    def semantic_route(*args, **kwargs):
        base = retrieve(*args, **kwargs)
        return replace(base, route="pointer", p_s=base.p_e)

    monkeypatch.setattr(model.memory, "retrieve", semantic_route)
    decoder = ObservedDecoder(model, [], detailed=False, context_policy=policy,
                              lambda_val=0.0, use_depletion_bonus=False)
    decoder.memory.history = history
    decoder.step(State(model.vectors, model.automaton, model.config))
    row = decoder.rows[0]
    assert row["context"]["weight"] == weight
    assert row["context"]["semantic_weight_auxiliary_fields"] == model.config.lambda_r
    assert row["context"]["semantic_weight_final_word"] == (1 - weight) * model.config.lambda_r
    assert row["effective_lambda_r"] == row["context"]["semantic_weight_final_word"]
    assert row["context"]["fallback_kind"] == fallback
    assert row["context"]["global_fallback"] == (fallback is not None)


def test_anchor_probe_counts_unobserved_positions_after_no_candidates(model, monkeypatch):
    step = ObservedDecoder.step

    def stop_second(decoder, *args, **kwargs):
        chosen, token, info = step(decoder, *args, **kwargs)
        if len(decoder.rows) == 2:
            decoder.rows[-1]["prediction"] = None
            return None, None, info
        return chosen, token, info

    monkeypatch.setattr(ObservedDecoder, "step", stop_second)
    report = run_anchor_probe(model, model.training_documents)
    baseline = report["runs"]["baseline"]
    assert all(doc["termination"] == "no_candidates" for doc in baseline["documents"])
    assert all(doc["steps"] == 1 for doc in baseline["documents"])
    assert [(r["document"], r["position"]) for r in report["anchor_probe"]["rows"]] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    for summary in report["anchor_probe"]["summary"].values():
        assert summary["positions"] == 7
        assert summary["observed_positions"] == 4
        assert summary["unobserved_positions"] == 3


def test_v203_reports_candidate_positions_beyond_terminated_baseline(model, monkeypatch):
    step = ObservedDecoder.step

    def stop_baseline(decoder, *args, **kwargs):
        chosen, token, info = step(decoder, *args, **kwargs)
        if not isinstance(decoder.memory, ContextMemory) and len(decoder.rows) == 2:
            decoder.rows[-1]["prediction"] = None
            return None, None, info
        return chosen, token, info

    monkeypatch.setattr(ObservedDecoder, "step", stop_baseline)
    report = run_v203(model, model.training_documents)
    for name, run in report["runs"].items():
        if name == "global":
            assert all(doc["termination"] == "no_candidates" for doc in run["documents"])
            continue
        comparison = run["state_comparison"]
        assert comparison["equal_shared_states"] == 4
        assert comparison["baseline_only_positions"] == []
        assert comparison["candidate_only_positions"] == [[0, 2], [0, 3], [1, 2]]


def test_v203_rejects_changed_shared_state_even_with_unchanged_summary_norms(model, monkeypatch):
    import scripts.diagnose_v2_spec as diagnostic

    original = diagnostic.observe

    def corrupt_digest(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("context_policy"):
            result["rows"][0]["causal_state_sha256"] = "different-state"
        return result

    monkeypatch.setattr(diagnostic, "observe", corrupt_digest)
    with pytest.raises(AssertionError, match="shared TF state trajectory"):
        run_v203(model, model.training_documents)


@pytest.mark.parametrize("experiment,offset,count,message", [
    ("v2.0.3", 0, 16, "Run under tools/limited_run.py"),
    ("v2.0.3", 16, 64, "Run under tools/limited_run.py"),
    ("v2.0.3", 0, 17, "Require 1 <= dev-count <= 16"),
    ("v2.0.3", 16, 65, "Require 1 <= dev-count <= 64"),
    ("v2.0.3", 8, 16, "dev-offset=16 is reserved"),
    ("v2.0.3-probe", 16, 16, "dev-offset=16 is reserved"),
    ("v2.0.3", 0, 0, "Require 1 <= dev-count <= 16"),
])
def test_v203_cli_reserves_confirmation_slice_before_loading(monkeypatch, capsys, experiment, offset, count, message):
    import scripts.diagnose_v2_spec as diagnostic

    monkeypatch.setattr(diagnostic, "in_capped_job", lambda: False)
    with pytest.raises(SystemExit) as error:
        diagnostic.main(["--checkpoint", "unused.npz", "--output", "unused.json", "--experiment", experiment,
                         "--dev-offset", str(offset), "--dev-count", str(count)])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["teacher_forcing", "autonomous"])
@pytest.mark.parametrize("policy", [None, "cosine", "uniform"])
def test_dynamics_capture_preserves_decoder_predictions_transitions_and_full_state(model, mode, policy):
    before = model.fingerprint()
    document = model.training_documents[0]
    decoders = [ObservedDecoder(model, document, detailed=False, context_policy=policy,
                               lambda_val=0.0, use_depletion_bonus=False, capture_dynamics=capture)
                for capture in (False, True)]
    states = [ObservedState(model), ObservedState(model)]
    results = [decoder.run(document, mode, state=state, max_steps=8, trace=True,
                           oracle_boundary=mode == "teacher_forcing", oracle_concept=False)
               for decoder, state in zip(decoders, states)]
    assert results[0] == results[1]
    assert states[0].measurements == states[1].measurements
    assert state_payload(states[0]) == state_payload(states[1])
    assert causal_state_digest(states[0]) == causal_state_digest(states[1])
    assert decoders[0].config == decoders[1].config == replace(model.config, lambda_m=0.0, beta_a=0.0)
    assert len(decoders[0].rows) == len(decoders[1].rows)
    for plain, captured in zip(decoders[0].rows, decoders[1].rows):
        assert "dynamics" not in plain
        assert {key: value for key, value in captured.items() if key != "dynamics"} == plain
    assert model.fingerprint() == before


@pytest.mark.parametrize("mode", ["teacher_forcing", "autonomous"])
def test_observe_dynamics_flag_is_observational_and_resets_history_per_document(model, mode):
    document = model.training_documents[0]
    options = dict(detailed=False, context_policy="cosine", lambda_val=0.0,
                   use_depletion_bonus=False, max_steps=5, oracle_boundary=mode == "teacher_forcing")
    before = model.fingerprint()
    plain = observe(model, [document, document], mode, **options)
    captured = observe(model, [document, document], mode, capture_dynamics=True, **options)
    stripped = deepcopy(captured)
    for row in stripped["rows"]:
        row.pop("dynamics")
    assert stripped == plain
    groups = [[row for row in captured["rows"] if row["document"] == i] for i in (0, 1)]
    assert [r["dynamics"] for r in groups[0]] == [r["dynamics"] for r in groups[1]]
    for group in groups:
        first = group[0]["dynamics"]
        assert first["history_distance"] is None
        assert first["novel_record_fraction"] == 1.0
        assert all(first[name] is None for name in ("h_raw_norm", "innovation_norm", "carry_norm"))
    assert model.fingerprint() == before



def test_dynamics_are_preselection_and_raw_norms_belong_to_last_consumed_token(model):
    dogs, sing, punctuation = model.training_documents[0]
    document = [dogs, sing, punctuation, model.training_documents[1][0]]
    decoder = ObservedDecoder(model, document, detailed=False, context_policy="cosine",
                              capture_dynamics=True, lambda_val=0.0, use_depletion_bonus=False)
    state = ObservedState(model)
    previous, last_update = None, None
    for position in range(len(document) + 1):
        before = deepcopy(state_payload(state))
        before_digest = causal_state_digest(state)
        key = state.key().copy()
        history = [token.text for token in document[max(0, position - 3):position]]
        recurrent = recurrent_state_digest(state, history, previous)
        _, _, info = decoder.step(state, previous)
        row = decoder.rows[-1]
        dynamics = row["dynamics"]
        assert state_payload(state) == before
        assert row["causal_state_sha256"] == before_digest
        assert dynamics["recurrent_sha256"] == recurrent
        np.testing.assert_array_equal(dynamics["h"], before["vectors"]["h"])
        np.testing.assert_array_equal(dynamics["key"], key)
        assert row["context"]["history"] == history
        for name in ("h_raw_norm", "innovation_norm", "carry_norm"):
            if last_update is None:
                assert dynamics[name] is None
            else:
                assert dynamics[name] == pytest.approx(last_update[name])
        if position == len(document):
            break
        consumed = document[position]
        concept = model.vocabulary.concept(consumed)
        prior_h = np.zeros_like(state.h) if state.boundary_pending else state.h.copy()
        decay = model.vectors.lambdas
        carry = decay * np.roll(prior_h, -1)
        innovation = (1 - decay) * model.vectors.input(consumed, concept)
        raw = carry + innovation
        last_update = {"h_raw_norm": float(np.linalg.norm(raw)),
                       "innovation_norm": float(np.linalg.norm(innovation)),
                       "carry_norm": float(np.linalg.norm(carry))}
        update = state.advance(consumed, predicted_role=consumed.role, predicted_concept=concept,
                               forced_action="STAY", boundary=consumed is punctuation)
        state.last_word = consumed.text
        previous = None if update["boundary"] else info["retrieval"].node
        np.testing.assert_allclose(state.h, raw / np.linalg.norm(raw), atol=1e-14)
    assert decoder.rows[3]["state"] == "BOUNDARY"
    assert decoder.rows[3]["dynamics"]["h_raw_norm"] > 0
    assert decoder.rows[4]["dynamics"]["carry_norm"] == 0



def test_state_payload_contains_serializable_full_vectors_and_nested_frames(model):
    state = State(model.vectors, model.automaton, model.config)
    state.r, state.predicate, state.length = "PRED", "sing", 3
    state.B[:2] = [0.6, 0.8]
    state.filled.update({"SUBJ", "PRED"})
    state.role_depletion["SUBJ"] = 0.3
    state._apply_action("REL", "PUSH")
    state.surface_words = ["Dogs", "sing"]
    state.last_word = "sing"
    before = causal_state_digest(state)
    payload = state_payload(state)
    assert {name: payload[name] for name in state.snapshot()} == state.snapshot()
    assert payload["surface_words"] == ["Dogs", "sing"]
    assert payload["last_word"] == "sing"
    assert set(payload["vectors"]) == {"h", "B", "S", "l", "a"}
    for name, values in payload["vectors"].items():
        np.testing.assert_array_equal(values, getattr(state, name))
    assert payload["frames"] == [{"r": "PRED", "B": [0.6, 0.8] + [0.0] * 254,
                                  "predicate": "sing", "filled": ["PRED", "SUBJ"],
                                  "role_depletion": {"SUBJ": 0.3}, "length": 3}]
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    assert causal_state_digest(state) == before



def test_recurrent_hash_ignores_absolute_position_and_counters_but_causal_hash_does_not(model):
    state = State(model.vectors, model.automaton, model.config)
    history = ["Dogs", "sing"]
    recurrent = recurrent_state_digest(state, history, None)
    causal = causal_state_digest(state)
    state.absolute_pos += 100
    assert recurrent_state_digest(state, history, None) == recurrent
    assert causal_state_digest(state) != causal
    causal = causal_state_digest(state)
    state.counters["boundary_reset"] += 3
    state.counters["diagnostic_query"] += 11
    assert recurrent_state_digest(state, history, None) == recurrent
    assert causal_state_digest(state) != causal
    assert history == ["Dogs", "sing"]
    assert state.absolute_pos == 100
    assert state.counters == {"boundary_reset": 3, "diagnostic_query": 11}



def test_recurrent_hash_detects_equal_norm_changes_in_every_dynamic_array(model):
    for name in ("h", "B", "S", "l", "a"):
        state = State(model.vectors, model.automaton, model.config)
        array = getattr(state, name).reshape(-1)
        array[:] = 2
        array[:2] = [3, 4]
        before = recurrent_state_digest(state, [], None)
        snapshot = state.snapshot()
        array[0], array[1] = array[1], array[0]
        assert state.snapshot() == snapshot, name
        assert recurrent_state_digest(state, [], None) != before, name



def test_recurrent_hash_covers_frames_structure_context_and_previous_semantic_node(model):
    mutations = {
        "r": lambda s: setattr(s, "r", "OBJ"),
        "p": lambda s: setattr(s, "p", 2),
        "predicate": lambda s: setattr(s, "predicate", "sing"),
        "length": lambda s: setattr(s, "length", 7),
        "last_action": lambda s: setattr(s, "last_action", "POP"),
        "boundary_pending": lambda s: setattr(s, "boundary_pending", True),
        "filled": lambda s: s.filled.add("OBJ"),
        "role_depletion": lambda s: s.role_depletion.update({"OBJ": 0.25}),
        "surface_words": lambda s: s.surface_words.append("Dogs"),
        "last_word": lambda s: setattr(s, "last_word", "Dogs"),
        "frame_B": lambda s: s._frames[0]["B"].__setitem__(slice(0, 2), [0.8, 0.6]),
        "frame_r": lambda s: s._frames[0].__setitem__("r", "OBJ"),
        "frame_predicate": lambda s: s._frames[0].__setitem__("predicate", "sing"),
        "frame_length": lambda s: s._frames[0].__setitem__("length", 7),
        "frame_filled": lambda s: s._frames[0]["filled"].add("OBJ"),
        "frame_depletion": lambda s: s._frames[0]["role_depletion"].update({"OBJ": 0.25}),
    }
    for name, mutate in mutations.items():
        state = State(model.vectors, model.automaton, model.config)
        state.B[:2] = [0.6, 0.8]
        state._apply_action("REL", "PUSH")
        before = recurrent_state_digest(state, ["Dogs"], None)
        h = state.h.copy()
        mutate(state)
        np.testing.assert_array_equal(state.h, h)
        assert recurrent_state_digest(state, ["Dogs"], None) != before, name
    state = State(model.vectors, model.automaton, model.config)
    before = recurrent_state_digest(state, ["Dogs", "sing"], None)
    assert recurrent_state_digest(state, ["sing", "Dogs"], None) != before
    assert recurrent_state_digest(state, ["Dogs", "sing"], 0) != before
    assert recurrent_state_digest(state, ["Dogs", "sing"], 0) != recurrent_state_digest(state, ["Dogs", "sing"], 1)


@pytest.mark.parametrize("scores,labels,expected", [
    ([0, 1, 2, 3], [False, False, True, True], 1.0),
    ([3, 2, 1, 0], [False, False, True, True], 0.0),
    ([1, 1, 1, 1], [False, True, False, True], 0.5),
    ([0, 1, 1, 2], [False, False, True, True], 0.875),
    ([1, 2, 0, 1], [True, True, False, False], 0.875),
    ([0, 1], [False, False], None),
    ([0, 1], [True, True], None),
    ([], [], None),
])
def test_binary_auc_handles_ties_order_direction_and_missing_class(scores, labels, expected):
    actual = binary_auc(scores, labels)
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected)
        assert binary_auc(scores[::-1], labels[::-1]) == pytest.approx(expected)


@pytest.mark.parametrize("values,labels,sign,threshold,tp,fp,balanced", [
    ([0, 1, 2, 3], [False, False, True, True], 1, 2, 2, 0, 1.0),
    ([0, 1, 2, 3], [True, True, False, False], -1, -1, 2, 0, 1.0),
    ([0, 1, 2, 3], [False, True, False, True], 1, 3, 1, 0, 0.75),
    (list(range(10)), [False] * 5 + [True, True] + [False] * 3, 1, 5, 2, 3, 0.8125),
])
def test_stop_threshold_fits_both_directions_balanced_accuracy_and_fewer_fp_ties(
        values, labels, sign, threshold, tp, fp, balanced):
    expected = {"sign": sign, "threshold": threshold, "train_balanced_accuracy": balanced,
                "train_tp": tp, "train_fp": fp, "train_positive": sum(labels),
                "train_negative": len(labels) - sum(labels)}
    assert fit_stop_threshold(values, labels) == expected
    assert fit_stop_threshold(values[::-1], labels[::-1]) == expected



@pytest.mark.parametrize("values", [
    [0.4] * 5,
    [0.19999999999999993, 0.2, 0.19999999999999996, 0.2, 0.2],
    [1e6, 1e6 + 1e-7, 1e6, 1e6, 1e6],
])
def test_stop_threshold_rejects_constant_and_roundoff_only_signals(values):
    assert fit_stop_threshold(values, [False, True, False, True, False]) is None


@pytest.mark.parametrize("values,labels", [([], []), ([1, 2], [False, False]), ([1, 2], [True, True])])
def test_stop_threshold_requires_both_train_classes(values, labels):
    assert fit_stop_threshold(values, labels) is None


@pytest.mark.parametrize("sign", [1, -1])
def test_stop_signal_heldout_confusion_uses_frozen_train_threshold_and_excludes_unlabelled(monkeypatch, sign):
    threshold = fit_stop_threshold([sign * value for value in (0, 1, 2, 3)], [False, False, True, True])
    assert threshold["sign"] == sign
    rows = [{"gold": gold, "dynamics": {"probe": sign * value if value is not None else None}}
            for gold, value in (("EOS", 2), ("EOS", 0), ("word", 3), ("word", 1), ("word", 0),
                                (None, 100), ("EOS", None), ("word", None))]
    original_rows, original_threshold = deepcopy(rows), dict(threshold)

    def forbidden(*args, **kwargs):
        pytest.fail("Held-out stop metrics must not refit thresholds")

    monkeypatch.setattr(diagnostic, "fit_stop_threshold", forbidden)
    metrics = stop_signal_metrics(rows, "probe", threshold)
    assert metrics == pytest.approx({"observed": 5, "tp": 1, "fp": 1, "fn": 1, "tn": 2,
                                     "auc": 5 / 12, "precision": 0.5, "recall": 0.5,
                                     "false_positive_rate": 1 / 3})
    assert rows == original_rows and threshold == original_threshold
    empty = stop_signal_metrics(rows[5:], "probe", threshold)
    assert empty == {"observed": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0,
                     "auc": None, "precision": 0, "recall": 0, "false_positive_rate": 0}



def _synthetic_dynamics_rows(hashes):
    return [{"dynamics": {"recurrent_sha256": value, "h": [0.6, 0.8], "key": [1.0, 0.0],
                           "pca": [0.0, 0.0, 0.0]}} for value in hashes]


@pytest.mark.parametrize("period", [1, 2, 3, 32, 33])
def test_recurrence_requires_three_complete_blocks_and_finds_known_period(period):
    hashes = ["warmup"] + [f"state-{i}" for i in range(period)] * 3
    rows = _synthetic_dynamics_rows(hashes)
    result = recurrence_probe(rows)
    assert result["positions"] == len(hashes)
    assert result["exact_three_cycle_matches"] == [{"start_index0": 1, "period": period, "verified_cycles": 3}]
    assert set(result["lags"]) == {str(i) for i in range(1, period + 1)}
    assert result["lags"][str(period)]["h_l2"]["n"] == len(rows) - period
    assert result["lags"][str(period)]["h_l2"]["max"] == 0
    assert recurrence_probe(rows[:-1])["exact_three_cycle_matches"] == []


@pytest.mark.parametrize("hashes", [
    ["only"],
    ["a", "b"] * 2,
    ["a", "b", "a", "b", "a", "changed"],
    [f"unique-{i}" for i in range(99)],
])
def test_equal_h_key_and_pca_do_not_make_nonrecurrent_state_a_cycle(hashes):
    result = recurrence_probe(_synthetic_dynamics_rows(hashes))
    assert result["exact_three_cycle_matches"] == []
    assert len(result["lags"]) == len(hashes) // 3
    for lag in result["lags"].values():
        assert lag["h_l2"]["max"] == lag["key_l2"]["max"] == 0



def test_recurrence_reports_full_space_lag_distances_not_pca_distances():
    rows = _synthetic_dynamics_rows([f"state-{i}" for i in range(6)])
    for i, row in enumerate(rows):
        row["dynamics"]["h"] = [3.0 * i, 4.0 * i]
        row["dynamics"]["key"] = [0.0, 2.0 * i]
    result = recurrence_probe(rows)
    assert result["exact_three_cycle_matches"] == []
    for lag in (1, 2):
        for name, magnitude in (("h_l2", 5.0 * lag), ("key_l2", 2.0 * lag)):
            measured = result["lags"][str(lag)][name]
            assert measured["n"] == 6 - lag
            assert all(measured[key] == pytest.approx(magnitude)
                       for key in ("min", "p10", "median", "mean", "p90", "max"))



def test_recurrence_rejects_actual_equal_h_states_with_different_hidden_frames(model):
    state = State(model.vectors, model.automaton, model.config)
    state._apply_action("REL", "PUSH")
    h, key = state.h.copy(), state.key().copy()
    rows = []
    for i in range(9):
        state._frames[0]["length"] = i
        np.testing.assert_array_equal(state.h, h)
        np.testing.assert_array_equal(state.key(), key)
        rows.append({"dynamics": {"h": h.tolist(), "key": key.tolist(), "pca": [0, 0, 0],
                                  "recurrent_sha256": recurrent_state_digest(state, [], None)}})
    assert len({r["dynamics"]["recurrent_sha256"] for r in rows}) == len(rows)
    assert recurrence_probe(rows)["exact_three_cycle_matches"] == []



def test_dynamics_energy_uses_full_static_bank_and_novelty_uses_record_history(model, monkeypatch):
    config = replace(model.config, gamma=2.0, k_mem=2)
    keys = np.zeros((4, 128))
    keys[0, 0], keys[1, 1], keys[2, 0], keys[3, 1] = 1, 1, -1, -1
    dogs, birds = model.training_documents[0][0], model.training_documents[1][0]
    records = [Record(token, "SUBJ", model.vocabulary.concept(token), "NONE", document=i, position=0)
               for i, token in enumerate((dogs, dogs, dogs, birds))]
    bank = Memory(keys, records, config)
    monkeypatch.setattr(model, "memory", bank)
    monkeypatch.setattr(model, "config", config)
    decoder = ObservedDecoder(model, [], detailed=False, capture_dynamics=True)
    state = ObservedState(model)
    before = model.fingerprint()
    diagonal = 0.6 * keys[0] + 0.8 * keys[1]
    queries = [keys[0], keys[2], keys[1], keys[0], keys[3], diagonal]
    expected_ids = [[0, 1], [2, 1], [1, 0], [0, 1], [3, 0], [1, 0]]
    expected_novelty = [1.0, 0.5, 0.0, 0.0, 0.5, 0.0]
    expected_history = [None, 2.0, 1.0, 0.0, 1.0, 0.2]
    for position, query in enumerate(queries):
        monkeypatch.setattr(state, "key", lambda q=query: q.copy())
        _, _, info = decoder.step(state)
        dynamics = decoder.rows[-1]["dynamics"]
        similarities = [float(bank_key @ query) for bank_key in keys]
        energy = -math.log(sum(math.exp(config.gamma * value) for value in similarities) / len(keys)) / config.gamma
        selected_energy = -math.log(sum(math.exp(config.gamma * similarities[i])
                                         for i in expected_ids[position]) / config.k_mem) / config.gamma
        assert dynamics["similarity_energy"] == pytest.approx(energy)
        assert dynamics["similarity_energy"] != pytest.approx(selected_energy)
        assert dynamics["memory_distance"] == pytest.approx(0.2 if position == 5 else 0.0)
        assert dynamics["indices"] == expected_ids[position]
        assert dynamics["novel_record_fraction"] == expected_novelty[position]
        if expected_history[position] is None:
            assert dynamics["history_distance"] is None
        else:
            assert dynamics["history_distance"] == pytest.approx(expected_history[position])
        if position == 4:
            p = math.exp(2) / (1 + math.exp(2))
            assert dynamics["word_entropy"] == pytest.approx(-p * math.log(p) - (1 - p) * math.log(1 - p))
            assert set(info["retrieval"].probabilities[0]) == {"Dogs", "Birds"}
        else:
            assert dynamics["word_entropy"] == pytest.approx(0.0)
    assert model.fingerprint() == before
    np.testing.assert_array_equal(bank.keys, keys)
    assert len(bank.records) == 4



def test_dynamics_similarity_energy_is_stable_for_large_gamma(model, monkeypatch):
    config = replace(model.config, gamma=1000.0)
    keys = np.zeros((2, 128))
    keys[0, 0], keys[1, 0] = 1, -1
    bank = Memory(keys, model.memory.records[:2], config)
    monkeypatch.setattr(model, "memory", bank)
    monkeypatch.setattr(model, "config", config)
    state = ObservedState(model)
    monkeypatch.setattr(state, "key", lambda: keys[0].copy())
    decoder = ObservedDecoder(model, [], detailed=False, capture_dynamics=True)
    decoder.step(state)
    energy = decoder.rows[0]["dynamics"]["similarity_energy"]
    assert math.isfinite(energy)
    assert energy == pytest.approx(-1 + math.log(2) / 1000)



def test_dynamics_tiny_full_runner_fits_only_train_and_keeps_eos_shadow_only(model, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Dynamics diagnostics must not train the model or construct EOS interventions")

    monkeypatch.setattr(model, "fit", forbidden)
    monkeypatch.setattr(model.automaton, "fit", forbidden)
    monkeypatch.setattr(diagnostic, "score_variants", forbidden)
    original_observe, original_svd, original_fit = diagnostic.observe, np.linalg.svd, diagnostic.fit_stop_threshold
    observations, svd_inputs, fitted = [], [], []

    def record_observe(owner, documents, mode, **kwargs):
        observations.append((documents, mode, dict(kwargs)))
        return original_observe(owner, documents, mode, **kwargs)

    def record_svd(values, **kwargs):
        svd_inputs.append(values.copy())
        return original_svd(values, **kwargs)

    def record_fit(values, labels):
        result = original_fit(values, labels)
        fitted.append((list(values), list(labels), deepcopy(result)))
        return result

    monkeypatch.setattr(diagnostic, "observe", record_observe)
    monkeypatch.setattr(np.linalg, "svd", record_svd)
    monkeypatch.setattr(diagnostic, "fit_stop_threshold", record_fit)
    dogs, sing, punctuation = model.training_documents[0]
    documents = [list(reversed(model.training_documents[1])), [dogs, punctuation, dogs, sing]]
    before = model.fingerprint()
    report = run_dynamics_probe(model, documents)
    assert report["diagnostic_version"] == "2.0.4-dynamics"
    assert report["protocol"]["not_acceptance"]
    assert not report["protocol"]["test_evaluated"] and not report["protocol"]["production_changed"]
    assert "shadow-only" in report["protocol"]["EOS"]
    assert "not a Lyapunov or physical energy" in report["protocol"]["energy"]
    assert set(report["runs"]) == set(report["autonomous_dynamics"]) == {"global", "context_cosine", "context_uniform"}
    assert len(observations) == 4
    assert observations[0][0] is model.training_documents
    assert [options.get("context_policy") for _, _, options in observations] == [None, None, "cosine", "uniform"]
    assert all(docs is documents for docs, _, _ in observations[1:])
    for _, mode, options in observations:
        assert mode == "teacher_forcing"
        assert options["capture_dynamics"] and not options["detailed"]
        assert options["lambda_val"] == 0 and not options["use_depletion_bonus"]
        assert not options.get("gold_replay", False) and not options.get("use_oracle_concept", False)
    train = report["train_dynamics"]
    train_h = np.asarray([row["dynamics"]["h"] for row in train["rows"]])
    assert len(train_h) == sum(len(doc) + 1 for doc in model.training_documents)
    assert train_h.shape[1] == 256
    assert np.any((train_h != 0) & (train_h != 1))
    center, components = np.asarray(report["pca"]["mean"]), np.asarray(report["pca"]["components"])
    assert report["pca"]["fit_split"] == "checkpoint train TF only"
    assert report["pca"]["spike_data"] is False
    np.testing.assert_allclose(center, train_h.mean(axis=0), atol=1e-14)
    assert len(svd_inputs) == 1
    np.testing.assert_allclose(svd_inputs[0], train_h - center, atol=1e-14)
    assert components.shape == (3, 256)
    np.testing.assert_allclose(components @ components.T, np.eye(3), atol=1e-12)
    assert all(component[np.argmax(np.abs(component))] >= 0 for component in components)
    projected = (train_h - center) @ components.T
    explained = (projected ** 2).sum(axis=0) / ((train_h - center) ** 2).sum()
    np.testing.assert_allclose(report["pca"]["explained_variance_ratio"], explained, atol=1e-12)
    for run in [train, *report["runs"].values(), *report["autonomous_dynamics"].values()]:
        for row in run["rows"]:
            np.testing.assert_allclose(row["dynamics"]["pca"],
                                       (np.asarray(row["dynamics"]["h"]) - center) @ components.T, atol=1e-12)
    names = ("h_raw_norm", "innovation_norm", "carry_norm", "memory_distance", "similarity_energy",
             "history_distance", "novel_record_fraction", "word_entropy")
    assert set(report["stopping_signals"]) == set(names)
    assert len(fitted) == len(names)
    continued_after_crossing = False
    for name, (values, labels, threshold) in zip(names, fitted):
        available = [r for r in train["rows"] if r["dynamics"][name] is not None]
        assert values == [r["dynamics"][name] for r in available]
        assert labels == [r["gold"] == "EOS" for r in available]
        stop = report["stopping_signals"][name]
        assert stop["train_threshold"] == threshold
        assert stop["train_values"] == distribution(values)
        if threshold is None:
            assert "numerically constant" in stop["unavailable_reason"]
            assert "dev" not in stop and "autonomous_shadow_crossings_index0" not in stop
            continue
        assert stop["unavailable_reason"] is None
        for policy, run in report["runs"].items():
            selected = [r for r in run["rows"] if r["gold"] is not None and r["dynamics"][name] is not None]
            predicted = [threshold["sign"] * r["dynamics"][name] >= threshold["threshold"] for r in selected]
            positive = [r["gold"] == "EOS" for r in selected]
            metrics = stop["dev"][policy]
            assert metrics["observed"] == len(selected)
            assert (metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]) == (
                sum(p and y for p, y in zip(predicted, positive)),
                sum(p and not y for p, y in zip(predicted, positive)),
                sum(not p and y for p, y in zip(predicted, positive)),
                sum(not p and not y for p, y in zip(predicted, positive)))
        for policy, auto in report["autonomous_dynamics"].items():
            crossings = [r["position"] for r in auto["rows"] if r["dynamics"][name] is not None
                         and threshold["sign"] * r["dynamics"][name] >= threshold["threshold"]]
            assert stop["autonomous_shadow_crossings_index0"][policy] == crossings
            continued_after_crossing |= any(p < auto["generation"]["steps"] - 1 for p in crossings)
    assert continued_after_crossing
    for name, policy in (("global", None), ("context_cosine", "cosine"), ("context_uniform", "uniform")):
        dev, auto = report["runs"][name], report["autonomous_dynamics"][name]
        assert dev["protocol"]["scorer_changes"] == {"lambda_m": 0.0, "beta_a": 0.0}
        assert dev["transitions"] == report["runs"]["global"]["transitions"]
        assert dev["protocol"]["state_config_unchanged"]
        assert all(r["gold"] is None and r["gold_upos"] is None for r in auto["rows"])
        assert auto["generation"]["budget"] == 128
        assert len(auto["rows"]) <= 128
        decoder = ObservedDecoder(model, [], detailed=False, context_policy=policy,
                                  lambda_val=0.0, use_depletion_bonus=False, capture_dynamics=False)
        state = ObservedState(model)
        expected = decoder.run(None, "autonomous", oracle_boundary=False, oracle_concept=False,
                               max_steps=128, state=state, trace=False)
        assert auto["generation"] == expected
        assert auto["transitions"] == state.measurements
        assert [r["causal_state_sha256"] for r in auto["rows"]] == [r["causal_state_sha256"] for r in decoder.rows]
        assert decoder.config == replace(model.config, lambda_m=0.0, beta_a=0.0)
        assert auto["recurrence"]["positions"] == len(auto["rows"])
        terminal = [r for r in dev["rows"] if r["gold"] == "EOS"]
        comparison = report["terminal_comparison"][name]
        assert comparison["tf_EOS_observed"] == len(terminal)
        assert comparison["tf_EOS_block_reasons"] == dict(Counter(reason for r in terminal for reason in r["eos_block_reasons"]))
        if len(auto["rows"]) > 15:
            step = auto["rows"][15]
            assert comparison["before_token_16"]["prediction"] == step["prediction"]
            assert comparison["before_token_16"]["signals"] == {signal: step["dynamics"][signal] for signal in names}
    assert len(fitted) == len(names)
    assert model.fingerprint() == before


@pytest.mark.parametrize("offset,count,message", [
    (16, 1, "dev-offset=16 is reserved"),
    (16, 16, "dev-offset=16 is reserved"),
    (0, 1, "Run under tools/limited_run.py"),
    (0, 17, "Require 1 <= dev-count <= 16"),
])
def test_dynamics_cli_rejects_confirmation_offset_before_loading(monkeypatch, capsys, offset, count, message):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid dynamics CLI arguments must not load data, run a model or write output")

    monkeypatch.setattr(diagnostic, "in_capped_job", lambda: False)
    monkeypatch.setattr(FrontierModel, "load", forbidden)
    monkeypatch.setattr(diagnostic, "load_cached_corpus", forbidden)
    monkeypatch.setattr(diagnostic, "digest", forbidden)
    monkeypatch.setattr(diagnostic, "run_dynamics_probe", forbidden)
    with pytest.raises(SystemExit) as error:
        diagnostic.main(["--checkpoint", "unused.npz", "--output", "unused.json",
                         "--experiment", "v2.0.4-dynamics", "--dev-offset", str(offset), "--dev-count", str(count)])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["teacher_forcing", "autonomous"])
def test_terminal_zero_state_noise_is_exactly_disabled(model, mode):
    options = dict(detailed=False, context_policy="uniform", lambda_val=0.0,
                   use_depletion_bonus=False, capture_dynamics=True, max_steps=5,
                   oracle_boundary=mode == "teacher_forcing")
    before = model.fingerprint()
    plain = observe(model, model.training_documents, mode, **options)
    disabled = observe(model, model.training_documents, mode, state_noise=0.0, noise_seed=97, **options)
    assert disabled == plain
    assert all("state_noise_l2" not in row for row in disabled["rows"])
    assert model.fingerprint() == before


def test_terminal_state_noise_matches_private_rng_and_preselection_boundary_state(model):
    seed, sigma = 37, 0.2
    decoder = ObservedDecoder(model, [], detailed=False, capture_dynamics=True,
                              state_noise=sigma, noise_seed=seed)
    state = ObservedState(model)
    rng = np.random.default_rng(seed)
    global_rng = np.random.get_state()
    fingerprint = model.fingerprint()
    dogs, _, punctuation = model.training_documents[0]
    previous = None
    for consumed in (None, dogs, punctuation, model.training_documents[1][0]):
        if consumed is not None:
            state.advance(consumed, predicted_role=consumed.role,
                          predicted_concept=model.vocabulary.concept(consumed),
                          forced_action="STAY", boundary=consumed is punctuation)
            state.last_word = consumed.text
        original_h = state.h
        before = deepcopy(state_payload(state))
        expected = state.h.copy()
        if np.linalg.norm(expected):
            expected += rng.normal(0, sigma / math.sqrt(expected.size), expected.shape)
            expected /= np.linalg.norm(expected)
        _, _, info = decoder.step(state, previous)
        row = decoder.rows[-1]
        np.testing.assert_allclose(state.h, expected, atol=1e-14)
        np.testing.assert_array_equal(original_h, before["vectors"]["h"])
        np.testing.assert_array_equal(row["dynamics"]["h"], state.h)
        assert row["causal_state_sha256"] == causal_state_digest(state)
        assert row["state_noise_l2"] == pytest.approx(np.linalg.norm(expected - before["vectors"]["h"]))
        assert row["h_norm"] == pytest.approx(0 if consumed is None else 1)
        after = state_payload(state)
        before["vectors"].pop("h")
        after["vectors"].pop("h")
        assert after.pop("h_norm") == pytest.approx(before.pop("h_norm"), abs=1e-14)
        assert after == before
        if consumed is punctuation:
            assert state.boundary_pending and row["state_noise_l2"] > 0
        previous = info["retrieval"].node
    after_rng = np.random.get_state()
    assert global_rng[0] == after_rng[0] and global_rng[2:] == after_rng[2:]
    np.testing.assert_array_equal(global_rng[1], after_rng[1])
    assert model.fingerprint() == fingerprint


def test_terminal_state_noise_is_seeded_per_document_and_changes_real_states(model):
    document = model.training_documents[0]
    options = dict(detailed=False, context_policy="uniform", capture_dynamics=True,
                   lambda_val=0.0, use_depletion_bonus=False)
    before = model.fingerprint()
    clean = observe(model, [document, document], "teacher_forcing", **options)
    noisy = observe(model, [document, document], "teacher_forcing", state_noise=.2, noise_seed=11, **options)
    repeat = observe(model, [document, document], "teacher_forcing", state_noise=.2, noise_seed=11, **options)
    next_seed = observe(model, [document], "teacher_forcing", state_noise=.2, noise_seed=12, **options)
    assert noisy == repeat
    second = [row for row in noisy["rows"] if row["document"] == 1]
    assert [{k: v for k, v in row.items() if k != "document"} for row in second] == [
        {k: v for k, v in row.items() if k != "document"} for row in next_seed["rows"]]
    assert all(row["state_noise_l2"] == 0 for row in noisy["rows"] if row["position"] == 0)
    assert any(row["state_noise_l2"] > 0 for row in noisy["rows"])
    assert any(a["causal_state_sha256"] != b["causal_state_sha256"]
               for a, b in zip(clean["rows"], noisy["rows"]))
    assert any(a["dynamics"]["h"] != b["dynamics"]["h"]
               for a, b in zip(noisy["rows"], next_seed["rows"]))
    assert all(row["h_norm"] == pytest.approx(1) for row in noisy["rows"] if row["position"])
    assert model.fingerprint() == before


@pytest.mark.parametrize("noise", [-.01, float("nan"), float("inf"), -float("inf")])
def test_terminal_rejects_negative_or_nonfinite_state_noise(model, noise):
    with pytest.raises(ValueError, match="state_noise"):
        ObservedDecoder(model, [], detailed=False, state_noise=noise)
    with pytest.raises(ValueError, match="state_noise"):
        observe(model, model.training_documents, "teacher_forcing", detailed=False, state_noise=noise)


def _terminal_row(value=0.0, gold="word", depth=0, document=0, position=0, prediction="word"):
    return {"gold": gold, "depth": depth, "document": document, "position": position,
            "prediction": prediction, "eos_E_mass": value, "eos_mixed_mass": .25,
            "dynamics": {"h": [value, 1.0], "word_entropy": .7, "memory_distance": .2,
                         "similarity_energy": -.3, "history_distance": None,
                         "novel_record_fraction": .5}}


@pytest.mark.parametrize("history", [None, 0.0, .375])
@pytest.mark.parametrize("include_h", [False, True])
def test_terminal_features_have_fixed_causal_order_and_no_label_or_length_leakage(history, include_h):
    row = _terminal_row(.6)
    row["dynamics"]["history_distance"] = history
    expected = ([.6, 1.0] if include_h else []) + [.6, .25, .7, .2, -.3,
                                                               history or 0, float(history is not None), .5]
    before = deepcopy(row)
    features = diagnostic.terminal_features(row, include_h=include_h)
    assert isinstance(features, np.ndarray) and features.dtype.kind == "f" and features.ndim == 1
    np.testing.assert_array_equal(features, expected)
    changed = deepcopy(row)
    changed.update(gold="EOS", gold_upos="X", gold_E_mass=1, gold_mixed_mass=1,
                   length=1000, position=1000, document=91, depth=8, prediction="EOS", future=["EOS"])
    changed["dynamics"].update(pca=[99, 99, 99], h_raw_norm=100, target=1)
    if not include_h:
        del changed["dynamics"]["h"]
    np.testing.assert_array_equal(diagnostic.terminal_features(changed, include_h=include_h), expected)
    features[:] = -999
    assert row == before


@pytest.mark.parametrize("gold", [None, "word", "EOS"])
def test_terminal_score_is_a_frozen_logit_or_raw_episodic_mass_without_labels(gold):
    row = _terminal_row(.6, gold=gold)
    head = {"kind": "linear", "include_h": True, "mean": [0.2] * 10,
            "scale": [2.0] * 10, "weights": [float(i) / 10 for i in range(10)] + [-.7]}
    before_row, before_head = deepcopy(row), deepcopy(head)
    expected = ((np.asarray([.6, 1, .6, .25, .7, .2, -.3, 0, 0, .5]) - .2) / 2
                @ np.asarray(head["weights"][:-1]) - .7)
    assert diagnostic.terminal_score(row, head) == pytest.approx(expected)
    assert diagnostic.terminal_score({"eos_E_mass": .6}, {"kind": "eos_mass"}) == .6
    row.pop("gold")
    assert diagnostic.terminal_score(row, head) == pytest.approx(expected)
    row["gold"] = gold
    assert row == before_row and head == before_head


@pytest.mark.parametrize("labels", [[], ["word", "word"], ["EOS", "EOS"]])
def test_terminal_fit_and_calibration_require_both_label_classes(labels):
    rows = [_terminal_row(i, gold=label) for i, label in enumerate(labels)]
    with pytest.raises(ValueError):
        diagnostic.fit_terminal_readout(rows)
    with pytest.raises(ValueError):
        diagnostic.calibrate_terminal_gate(rows, list(range(len(rows))))


@pytest.mark.parametrize("scores,labels,depths,budget,threshold,tp,fp", [
    ([0, 1, 2, 3], [False, False, True, True], [0] * 4, .01, 2, 2, 0),
    ([1, 1, 1, 1], [False, True, False, True], [0] * 4, .01, np.nextafter(1., np.inf), 0, 0),
    ([4, 3, 2, 1], [True, False, False, False], [0] * 4, 1., 4, 1, 0),
    ([4, 3, 2, 1], [True, False, True, False], [0] * 4, .5, 2, 2, 1),
    ([4, 3, 2, 1], [True, False, True, False], [0, 1, 0, 0], 0., 2, 2, 0),
    ([4, 3, 2, 1], [True, False, True, False], [1, 0, 0, 0], 0., np.nextafter(4., np.inf), 0, 0),
])
def test_terminal_calibration_respects_stack_budget_score_ties_and_reject_all(
        scores, labels, depths, budget, threshold, tp, fp):
    rows = [_terminal_row(gold="EOS" if label else "word", depth=depth)
            for label, depth in zip(labels, depths)]
    before = deepcopy(rows)
    expected = {"threshold": threshold, "max_fpr": budget, "calibration_positive": sum(labels),
                "calibration_negative": len(labels) - sum(labels), "calibration_tp": tp, "calibration_fp": fp}
    actual = diagnostic.calibrate_terminal_gate(rows, scores, max_fpr=budget)
    for key, value in expected.items():
        assert actual[key] == value, key
    assert actual == diagnostic.calibrate_terminal_gate(rows[::-1], scores[::-1], max_fpr=budget)
    assert rows == before
    assert fp <= math.floor(budget * (len(labels) - sum(labels)))


@pytest.mark.parametrize("opening,closing", list(diagnostic.SurfaceClosure.pairs.items()))
def test_surface_closure_defers_vote_until_matching_close(opening, closing):
    closure = diagnostic.SurfaceClosure()
    closure.consume(opening)
    closure.consume("word")
    closure.consume(".")
    assert not closure.decide(True, 0)
    assert closure.snapshot() == {"expected": [closing], "pending": True}
    closure.consume(closing)
    assert closure.decide(False, 0)
    assert not closure.decide(False, 1)


def test_surface_closure_nested_mismatched_and_normal_continuations():
    closure = diagnostic.SurfaceClosure()
    for word in ["(", "[", "word", "."]:
        closure.consume(word)
    assert not closure.decide(True, 0)
    closure.consume("]")
    assert not closure.decide(False, 0)
    assert closure.pending
    closure.consume(")")
    assert closure.decide(False, 0)
    closure.consume("continuation")
    assert not closure.pending and not closure.decide(False, 0)
    for word in ["(", "[", "."]:
        closure.consume(word)
    closure.decide(True, 0)
    closure.consume(")")
    assert closure.expected == [")", "]"]
    assert closure.unmatched_closers == 1 and not closure.pending
    closure.consume("]")
    closure.consume(")")
    assert not closure.decide(False, 0)


def test_surface_closure_does_not_predict_missing_opener_or_embedded_apostrophe():
    closure = diagnostic.SurfaceClosure()
    for word in ["I", "was", "fearing", "death", "."]:
        closure.consume(word)
    assert closure.decide(True, 0)
    closure.consume('"')
    assert closure.expected == ['"']
    closure = diagnostic.SurfaceClosure()
    for word in ["don't", "it's", "John's", "'s"]:
        closure.consume(word)
    assert closure.expected == []
    assert not closure.decide(False, 0)


def test_closure_shadow_is_causal_and_retains_full_denominator():
    documents = [[Token(w, w, "PUNCT") for w in ["(", "word", ".", ")"]]]
    rows = [_terminal_row(.9 if p == 3 else 0., gold=w, position=p, prediction=w)
            for p, w in enumerate(["(", "word", ".", ")", "EOS"])]
    rows[-1]["prediction"] = "word"
    head, gate = {"kind": "eos_mass"}, {"threshold": .8}
    original = diagnostic.terminal_probe_metrics({"rows": rows}, documents, head, gate)
    guarded = diagnostic.terminal_probe_metrics({"rows": rows}, documents, head, gate, closure_guard=True)
    assert original["first_stop_counts"] == {"early": 1}
    assert guarded["first_stop_counts"] == {"on_time": 1}
    assert guarded["first_stop_accuracy"] == {"correct": 5, "denominator": 5, "Acc_w": 1., "missing_predictions": 0}
    changed_future = [[*documents[0][:3], Token("other", "other", "NOUN")]]
    changed_rows = deepcopy(rows)
    changed_rows[3]["gold"] = "other"
    changed = diagnostic.terminal_probe_metrics({"rows": changed_rows}, changed_future, head, gate, closure_guard=True)
    assert guarded["decisions"][3]["closure"] == changed["decisions"][3]["closure"]
    assert not changed["decisions"][-1]["stop"]


def test_closure_shadow_cannot_recover_after_veto_exhausts_candidates():
    documents = [[Token(w, w, "PUNCT") for w in ["(", ".", ")"]]]
    rows = [_terminal_row(.9 if p == 2 else 0., gold=w, position=p, prediction=w)
            for p, w in enumerate(["(", ".", ")", "EOS"])]
    rows[2]["prediction"], rows[2]["top3"] = "EOS", [["EOS", 0.]]
    metrics = diagnostic.terminal_probe_metrics({"rows": rows}, documents,
        {"kind": "eos_mass"}, {"threshold": .8}, closure_guard=True)
    assert metrics["decisions"][2]["prediction"] is None
    assert metrics["decisions"][3]["stop"]
    assert metrics["first_stop_counts"] == {"no_stop": 1}
    assert metrics["first_stops"][0]["first_failure_position"] == 2
    assert metrics["first_stop_accuracy"] == {"correct": 2, "denominator": 4, "Acc_w": .5, "missing_predictions": 2}


@pytest.mark.parametrize("fallback", ["word", "BOUNDARY_CANDIDATE", None])
def test_closure_vetoes_baseline_eos_without_inventing_closer(model, monkeypatch, fallback):
    retrieval = model.memory.retrieve(np.zeros(128))
    word = model.training_documents[0][0]
    retrieval = replace(retrieval, tokens={"word": word})
    scores = {"EOS": 1., **({fallback: 0.} if fallback else {})}

    def parent(decoder, state, previous_node=None):
        row = _terminal_row(.9, prediction="EOS")
        row.pop("dynamics")
        decoder.rows.append(row)
        return ("EOS", "BOUNDARY", NONE, "EOS"), diagnostic.EOS_TOKEN, {
            "scores": scores, "retrieval": retrieval, "diagnostics": {}}

    monkeypatch.setattr(ObservedDecoder, "step", parent)
    opening = Token("(", "(", "PUNCT")
    state = ObservedState(model)
    state.advance(opening)
    state.last_word = opening.text
    decoder = diagnostic.TerminalDecoder(model, [], detailed=False, closure_guard=True,
        prefix_tokens=[opening], terminal_head={"kind": "eos_mass"}, terminal_gate={"threshold": .8})
    chosen, token, info = decoder.step(state)
    assert decoder.rows[-1]["terminal"]["closure"]["vetoed"]
    assert decoder.rows[-1]["prediction"] == fallback
    assert info["scores"] == scores
    if fallback is None:
        assert chosen is token is None
    else:
        assert chosen[0] == fallback
        assert token.text == ("Dogs" if fallback == "word" else fallback)
    decoder.step(state)
    assert decoder.closure.expected == [")"]


@pytest.mark.parametrize("policy", ["shadow", "joint"])
def test_closure_fallback_reapplies_metadata_policy_to_actual_word(model, monkeypatch, policy):
    opening = Token("(", "(", "PUNCT")
    state = ObservedState(model)
    state.advance(opening)
    state.last_word = opening.text
    retrieval = model.memory.retrieve(state.key())
    retrieval = replace(retrieval, prediction=("EOS", "MOD", NONE, "NONE"))

    def parent(decoder, state, previous_node=None):
        return ("EOS", "BOUNDARY", NONE, "EOS"), diagnostic.EOS_TOKEN, {
            "scores": {"EOS": 1., "Dogs": 0.}, "coverage": 0.,
            "retrieval": retrieval, "diagnostics": {}}

    monkeypatch.setattr(Decoder, "step", parent)
    decoder = diagnostic.TerminalDecoder(model, [], detailed=False, closure_guard=True,
        prefix_tokens=[opening], terminal_head={"kind": "eos_mass"}, terminal_gate={"threshold": 2.},
        metadata_policy=policy)
    chosen, token, info = decoder.step(state)
    metadata = decoder.rows[-1]["metadata"]
    assert decoder.rows[-1]["terminal"]["vetoed_metadata"]["word"] == "EOS"
    assert metadata["word"] == chosen[0] == token.text == "Dogs"
    assert metadata["proposal_changed"] and metadata["changed"] == (policy == "joint")
    assert metadata["proposed"]["role"] == "SUBJ"
    assert metadata["proposed"]["concept"] == model.vocabulary.concept(model.training_documents[0][0])
    assert chosen[1:] == (tuple(metadata["proposed"][key] for key in ("role", "concept", "boundary"))
                          if policy == "joint" else retrieval.prediction[1:])
    assert info["scores"] == {"EOS": 1., "Dogs": 0.}


def test_closure_actual_autonomous_consumption_carries_signal_across_core_reset(model, monkeypatch):
    words = ["(", "Dogs", ".", ")", "Dogs"]

    def parent(decoder, state, previous_node=None):
        position = len(decoder.rows)
        word = words[position]
        token = Token(word, word.lower(), "NOUN" if word == "Dogs" else "PUNCT")
        row = _terminal_row(.9 if position == 3 else 0., prediction=word, position=position)
        row.pop("dynamics")
        decoder.rows.append(row)
        return (word, "MOD", NONE, "NONE"), token, {
            "scores": {word: 0.}, "coverage": 0., "diagnostics": {},
            "retrieval": model.memory.retrieve(state.key())}

    monkeypatch.setattr(ObservedDecoder, "step", parent)
    decoder = diagnostic.TerminalDecoder(model, [], detailed=False, closure_guard=True,
        terminal_head={"kind": "eos_mass"}, terminal_gate={"threshold": .8})
    state = ObservedState(model)
    before = model.fingerprint()
    result = decoder.run(None, "autonomous", state=state, oracle_boundary=False, trace=False, max_steps=8)
    assert [p[0] for p in result["predictions"]] == ["(", "Dogs", ".", ")", "EOS"]
    assert result["termination"] == "eos"
    assert decoder.rows[3]["terminal"]["closure"]["vetoed"]
    assert decoder.rows[4]["terminal"]["fired"]
    assert decoder.rows[4]["terminal"]["score"] < .8
    assert model.fingerprint() == before


def test_closure_prefix_validation_and_recurrence_hash_include_pending_state(model):
    common = dict(detailed=False, capture_dynamics=True, closure_guard=True,
                  terminal_head={"kind": "eos_mass"}, terminal_gate={"threshold": 2.})
    first, second = [diagnostic.TerminalDecoder(model, [], **common) for _ in range(2)]
    first.closure.expected.append(")")
    second.closure.expected.append("]")
    first.step(ObservedState(model))
    second.step(ObservedState(model))
    a, b = first.rows[0]["dynamics"], second.rows[0]["dynamics"]
    assert a["core_recurrent_sha256"] == b["core_recurrent_sha256"]
    assert a["recurrent_sha256"] != b["recurrent_sha256"]
    state = ObservedState(model)
    state.absolute_pos = 5
    with pytest.raises(ValueError, match="actual prefix"):
        diagnostic.TerminalDecoder(model, [], **common).step(state)


def test_copying_metric_never_splices_training_documents():
    documents = [[Token(w, w, "NOUN") for w in words] for words in (("a", "b"), ("c", "d"))]
    predictions = [(w, "MOD", NONE, "NONE") for w in ("b", "c", "EOS")]
    metrics = diagnostic.copying_metrics(predictions, documents)
    assert metrics == {"generated_non_EOS": 2, "longest_contiguous_train_span": 1,
                       "longest_span_fraction": .5, "exact_train_document_matches": []}
    assert diagnostic.copying_metrics([], documents)["longest_contiguous_train_span"] == 0


def test_consistency_runner_freezes_head_before_dev_and_crosses_independent_controls(model, monkeypatch):
    documents = [model.training_documents[1]]
    original_observe = diagnostic.observe
    original_fit = diagnostic.fit_terminal_readout
    original_calibrate = diagnostic.calibrate_terminal_gate
    fitting, calibration, observations = [], [], []

    def fit(rows, **options):
        assert not observations and options == {"include_h": False}
        fitting.extend(rows)
        return original_fit(rows, **options)

    def calibrate(rows, scores):
        assert fitting and not observations
        calibration.extend(rows)
        return original_calibrate(rows, scores)

    def observe(owner, docs, mode, **options):
        if docs is documents:
            assert fitting and calibration
            observations.append(options["metadata_policy"])
        else:
            assert docs is model.training_documents and not fitting
        return original_observe(owner, docs, mode, **options)

    monkeypatch.setattr(diagnostic, "fit_terminal_readout", fit)
    monkeypatch.setattr(diagnostic, "calibrate_terminal_gate", calibrate)
    monkeypatch.setattr(diagnostic, "observe", observe)
    before = model.fingerprint()
    report = diagnostic.run_consistency_probe(model, documents)
    assert observations == ["shadow", "joint"]
    assert {row["document"] for row in fitting} == {0}
    assert {row["document"] for row in calibration} == {1}
    assert report["diagnostic_version"] == "2.0.6-consistency"
    assert not report["protocol"]["test_evaluated"]
    assert not report["protocol"]["primary_SNN_changed"]
    for name, group in report["metrics"].items():
        assert set(group) == {"baseline", "terminal", "close_terminal"}
        assert group["close_terminal"] == diagnostic.terminal_probe_metrics(
            report["runs"][name], documents, report["head"], report["gate"], closure_guard=True)
    assert set(report["autonomous"]) == {"empty", "round_open", "quote_open", "dev_prefix_0"}
    for group in report["autonomous"].values():
        assert set(group) == {"independent_terminal", "independent_closed", "joint_terminal", "joint_closed"}
        for auto in group.values():
            assert auto["generation"]["budget"] == 128
            assert all(row["gold"] is None for row in auto["rows"])
    assert model.fingerprint() == before


def test_terminal_calibration_bound_excludes_preserved_baseline_eos():
    rows = [_terminal_row(0., gold="word", position=0, prediction="EOS"),
            _terminal_row(0., gold="word", position=1),
            _terminal_row(0., gold="EOS", position=2)]
    gate = diagnostic.calibrate_terminal_gate(rows, [0., 0., 0.])
    assert gate["calibration_fp"] == 0
    assert "added trigger only" in gate["bound_scope"]
    documents = [[Token("word", "word", "NOUN")] * 2]
    result = diagnostic.terminal_probe_metrics({"rows": rows}, documents, {"kind": "eos_mass"}, gate)
    assert result["observed_confusion"]["fp"] == 1
    assert not any(row["trigger"] for row in result["decisions"])


@pytest.mark.parametrize("negative_count,expected_tp", [(99, 0), (100, 2)])
def test_terminal_calibration_floors_one_percent_negative_budget(negative_count, expected_tp):
    rows = [_terminal_row(gold="word") for _ in range(negative_count)] + [_terminal_row(gold="EOS")] * 2
    scores = [9.] + [0.] * (negative_count - 1) + [8., 7.]
    gate = diagnostic.calibrate_terminal_gate(rows, scores)
    assert gate["max_fpr"] == .01
    assert gate["calibration_negative"] == negative_count
    assert gate["calibration_tp"] == expected_tp
    assert gate["calibration_fp"] == (1 if expected_tp else 0)
    assert gate["threshold"] == (7. if expected_tp else np.nextafter(9., np.inf))


@pytest.mark.parametrize("include_h", [False, True])
@pytest.mark.parametrize("epochs", [1, 7])
def test_terminal_fit_matches_balanced_full_batch_gradients_and_unpenalized_bias(include_h, epochs):
    values = [-2., -1., 0., .5, 2.5, 4.]
    rows = [_terminal_row(value, gold="EOS" if i >= 4 else "word") for i, value in enumerate(values)]
    before = deepcopy(rows)
    l2 = .4
    head = diagnostic.fit_terminal_readout(rows, include_h=include_h, epochs=epochs, l2=l2)
    raw = np.asarray([([value, 1.] if include_h else []) + [value, .25, .7, .2, -.3, 0., 0., .5]
                      for value in values])
    mean, scale = raw.mean(axis=0), raw.std(axis=0)
    scale[scale < 1e-8] = 1
    np.testing.assert_allclose(head["mean"], mean, atol=1e-14)
    np.testing.assert_allclose(head["scale"], scale, atol=1e-14)
    design = np.column_stack(((raw - mean) / scale, np.ones(len(rows))))
    labels = np.asarray([0., 0., 0., 0., 1., 1.])
    sample_weight = np.asarray([1 / 8] * 4 + [1 / 4] * 2)
    spectral = np.linalg.svd(np.sqrt(sample_weight)[:, None] * design, compute_uv=False)[0] ** 2
    assert head["learning_rate"] == pytest.approx(.9 / (.25 * spectral + l2))
    weights = np.zeros(design.shape[1])
    for _ in range(epochs):
        gradient = np.zeros_like(weights)
        for x, target, weight in zip(design, labels, sample_weight):
            probability = float(np.exp(-np.logaddexp(0, -(x @ weights))))
            gradient += weight * (probability - target) * x
        gradient[:-1] += l2 * weights[:-1]
        weights -= head["learning_rate"] * gradient
    np.testing.assert_allclose(head["weights"], weights, atol=1e-13)
    logits = design @ weights
    expected_loss = sample_weight @ (np.logaddexp(0, logits) - labels * logits) + .5 * l2 * (weights[:-1] @ weights[:-1])
    assert head["initial_loss"] == pytest.approx(math.log(2))
    assert head["final_loss"] == pytest.approx(expected_loss)
    assert head["final_loss"] < head["initial_loss"]
    if epochs == 1:
        assert head["weights"][-1] == pytest.approx(0)
    else:
        assert abs(head["weights"][-1]) > 1e-6
    assert head["kind"] == "linear" and head["include_h"] is include_h
    assert (head["epochs"], head["l2"], head["fit_rows"], head["fit_positive"]) == (epochs, l2, 6, 2)
    assert json.loads(json.dumps(head, allow_nan=False)) == head
    assert diagnostic.fit_terminal_readout(rows, include_h=include_h, epochs=epochs, l2=l2) == head
    assert rows == before


def test_terminal_balanced_constant_features_do_not_learn_class_prior_or_nan():
    rows = [_terminal_row(1., gold="word") for _ in range(8)] + [_terminal_row(1., gold="EOS")]
    head = diagnostic.fit_terminal_readout(rows)
    assert (head["epochs"], head["l2"], head["fit_rows"], head["fit_positive"]) == (300, .01, 9, 1)
    np.testing.assert_array_equal(head["scale"], np.ones(10))
    np.testing.assert_allclose(head["weights"], np.zeros(11), atol=1e-12)
    assert head["final_loss"] == pytest.approx(math.log(2))
    assert json.loads(json.dumps(head, allow_nan=False)) == head


def test_terminal_shadow_metrics_keep_full_rows_baseline_eos_and_missing_suffixes(monkeypatch):
    a, b, c = [Token(word, word, "NOUN") for word in ("a", "b", "c")]
    documents = [[a, b, c], [a, b], [a], [a, b]]
    rows = [
        _terminal_row(0., "a", document=0, position=0, prediction="a"),
        _terminal_row(.8, "b", document=0, position=1, prediction="b"),
        _terminal_row(0., "c", document=0, position=2, prediction="c"),
        _terminal_row(0., "EOS", document=0, position=3, prediction="EOS"),
        _terminal_row(.9, "a", depth=1, document=1, position=0, prediction="a"),
        _terminal_row(0., "b", document=1, position=1, prediction="b"),
        _terminal_row(.8, "EOS", document=1, position=2, prediction="b"),
        _terminal_row(0., "a", document=2, position=0, prediction=None),
    ]
    run, head, gate = {"rows": rows}, {"kind": "eos_mass"}, {"threshold": .8}
    before = deepcopy((run, documents, head, gate))

    def forbidden(*args, **kwargs):
        pytest.fail("Held-out terminal metrics must not fit or calibrate")

    monkeypatch.setattr(diagnostic, "fit_terminal_readout", forbidden)
    monkeypatch.setattr(diagnostic, "calibrate_terminal_gate", forbidden)
    baseline = diagnostic.terminal_probe_metrics(run, documents)
    result = diagnostic.terminal_probe_metrics(run, documents, head, gate)
    assert result["observed_confusion"] == pytest.approx({
        "observed": 8, "tp": 2, "fp": 1, "fn": 0, "tn": 5, "score_auc": 13 / 24,
        "precision": 2 / 3, "recall": 1., "false_positive_rate": 1 / 6})
    assert {key: baseline["observed_confusion"][key] for key in ("tp", "fp", "fn", "tn")} == {
        "tp": 1, "fp": 0, "fn": 1, "tn": 6}
    assert baseline["first_stop_accuracy"] == {"correct": 6, "denominator": 12, "Acc_w": .5, "missing_predictions": 5}
    assert result["first_stop_accuracy"] == {"correct": 4, "denominator": 12, "Acc_w": 1 / 3, "missing_predictions": 7}
    assert result["first_stop_counts"] == {"early": 1, "on_time": 1, "no_stop": 2}
    assert result["first_stops"] == [
        {"document": 0, "first_position": 1, "gold_end_position": 3, "outcome": "early"},
        {"document": 1, "first_position": 2, "gold_end_position": 2, "outcome": "on_time"},
        {"document": 2, "first_position": None, "gold_end_position": 1, "outcome": "no_stop"},
        {"document": 3, "first_position": None, "gold_end_position": 2, "outcome": "no_stop"},
    ]
    assert result["gold_positions"] == baseline["gold_positions"] == 12
    assert result["unobserved_positions"] == baseline["unobserved_positions"] == 4
    assert len(result["decisions"]) == 8
    assert result["decisions"][3]["stop"] and not result["decisions"][3]["trigger"]
    assert not result["decisions"][4]["stop"] and not result["decisions"][4]["eligible"]
    assert (run, documents, head, gate) == before


@pytest.mark.parametrize("baseline,depth,threshold", [
    ("word", 0, .5), (None, 0, .5), ("word", 1, .5), (None, 1, .5),
    ("word", 0, .6), (None, 0, .6), ("EOS", 0, .6),
])
def test_terminal_decoder_intervention_is_stack_gated_and_preserves_parent_info(model, monkeypatch, baseline, depth, threshold):
    token = diagnostic.EOS_TOKEN if baseline == "EOS" else model.training_documents[0][0]
    chosen = None if baseline is None else (baseline, "SUBJ", NONE, "NONE")
    info = {"diagnostics": {"original_counter": 3}, "scores": {"word": -.2}}
    row = _terminal_row(.5, depth=depth, prediction=baseline)
    del row["gold"]

    def parent_step(decoder, state, previous_node=None):
        assert previous_node == 23
        decoder.rows.append(row)
        return chosen, token, info

    monkeypatch.setattr(ObservedDecoder, "step", parent_step)
    head, gate = {"kind": "eos_mass"}, {"threshold": threshold}
    before = deepcopy((head, gate))
    decoder = diagnostic.TerminalDecoder(model, [], detailed=False, terminal_head=head, terminal_gate=gate)
    state = State(model.vectors, model.automaton, model.config)
    state.p = depth
    digest = causal_state_digest(state)
    actual, actual_token, actual_info = decoder.step(state, 23)
    fired = depth == 0 and .5 >= threshold
    assert row["terminal"] == {"baseline_prediction": baseline, "score": .5, "threshold": threshold,
                                "eligible": depth == 0, "fired": fired}
    assert row["prediction"] == ("EOS" if fired else baseline)
    assert actual_info is info
    assert info["diagnostics"] == {"original_counter": 3, "terminal_gate_hit": int(fired)}
    assert info["scores"] == {"word": -.2}
    if fired:
        assert actual == ("EOS", "BOUNDARY", NONE, "EOS")
        assert actual_token is diagnostic.EOS_TOKEN
    else:
        assert actual is chosen and actual_token is token
    assert causal_state_digest(state) == digest
    assert (head, gate) == before


@pytest.mark.parametrize("depth", [0, 1])
def test_terminal_decoder_recovers_real_no_candidates_only_outside_stack(model, depth):
    decoder = diagnostic.TerminalDecoder(model, [], detailed=False, context_policy="markov",
        lambda_val=0., use_depletion_bonus=False, capture_dynamics=True,
        terminal_head={"kind": "eos_mass"}, terminal_gate={"threshold": -1.})
    decoder.memory.history = ["."]
    state = State(model.vectors, model.automaton, model.config)
    state.p = depth
    before = model.fingerprint()
    chosen, token, info = decoder.step(state)
    row = decoder.rows[-1]
    assert row["terminal"]["baseline_prediction"] is None
    assert row["eos_blocked"]
    assert info["diagnostics"]["invalid_eos_attempt"] == int(depth == 0)
    assert row["context"]["raw_prediction"] == "EOS"
    if depth:
        assert chosen is token is None
        assert not row["terminal"]["fired"]
        assert info["scores"]["EOS"] == -math.inf
        assert cfg_eos_invalid(state, "EOS", decoder.config)
    else:
        assert chosen == ("EOS", "BOUNDARY", NONE, "EOS") and token is diagnostic.EOS_TOKEN
        assert row["terminal"]["fired"]
    assert model.fingerprint() == before


@pytest.mark.parametrize("depth", [0, 1])
def test_decoder_rejects_a_coherent_eos_tuple_when_state_is_invalid(model, monkeypatch, depth):
    decoder = ObservedDecoder(model, model.training_documents[0], detailed=False,
                              lambda_val=0., use_depletion_bonus=False)
    state = State(model.vectors, model.automaton, model.config)
    if depth:
        State._apply_action(state, "PRED", "PUSH")
        state.predicate = "bark"

    monkeypatch.setattr(decoder, "scores", lambda *_args: ({"EOS": 0.0}, {}))
    monkeypatch.setattr(decoder.memory, "joint_field_prediction", lambda _retrieval, _word: {
        "fields": ("EOS", NONE, "EOS"), "probability": 1.0, "support": 1,
        "tuple_support": 1, "first_record": 0})
    chosen, token, info = decoder.step(state)

    assert chosen is token is None
    assert info["diagnostics"]["invalid_eos_attempt"] == 1
    assert cfg_eos_invalid(state, "EOS", decoder.config)


def test_terminal_decoder_decision_cannot_read_teacher_gold_or_document_length(model):
    head = {"kind": "linear", "include_h": True, "mean": [0.] * 264,
            "scale": [1.] * 264, "weights": [0.] * 264 + [2.]}
    options = dict(detailed=False, context_policy="uniform", capture_dynamics=True,
                   lambda_val=0., use_depletion_bonus=False, terminal_head=head,
                   terminal_gate={"threshold": 2.})
    decoders = [diagnostic.TerminalDecoder(model, document, **options)
                for document in ([], model.training_documents[0])]
    states = [ObservedState(model), ObservedState(model)]
    results = [decoder.step(state) for decoder, state in zip(decoders, states)]
    assert decoders[0].rows[0]["gold"] == "EOS"
    assert decoders[1].rows[0]["gold"] == "Dogs"
    assert results[0][0] == results[1][0] == ("EOS", "BOUNDARY", NONE, "EOS")
    assert decoders[0].rows[0]["terminal"] == decoders[1].rows[0]["terminal"]
    assert results[0][2]["scores"] == results[1][2]["scores"]
    assert results[0][2]["retrieval"].probabilities == results[1][2]["retrieval"].probabilities


@pytest.mark.parametrize("keywords", [{}, {"terminal_head": {"kind": "eos_mass"}}, {"terminal_gate": {"threshold": 1.}}])
def test_terminal_decoder_requires_explicit_head_and_gate(model, keywords):
    with pytest.raises(TypeError):
        diagnostic.TerminalDecoder(model, [], detailed=False, **keywords)


def test_terminal_runner_fits_and_calibrates_train_only_before_dev_with_frozen_controls(model, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Terminal experiment must not train core/automaton or construct legacy score interventions")

    monkeypatch.setattr(model, "fit", forbidden)
    monkeypatch.setattr(model.automaton, "fit", forbidden)
    monkeypatch.setattr(diagnostic, "score_variants", forbidden)
    original_observe = diagnostic.observe
    original_fit, original_calibrate = diagnostic.fit_terminal_readout, diagnostic.calibrate_terminal_gate
    observations, fitted, calibrated = [], [], []
    dev_started = False
    dogs, sing, punctuation = model.training_documents[0]
    documents = [[sing, dogs], [punctuation, dogs, sing]]

    def record_observe(owner, docs, mode, **options):
        nonlocal dev_started
        assert owner is model
        if docs is documents:
            dev_started = True
            assert len(fitted) == 3 and len(calibrated) == 4
        else:
            assert docs is model.training_documents
            assert not dev_started
        result = original_observe(owner, docs, mode, **options)
        observations.append((docs, mode, dict(options), result))
        return result

    def record_fit(rows, *args, **kwargs):
        assert not dev_started
        result = original_fit(rows, *args, **kwargs)
        fitted.append((list(rows), kwargs.get("include_h", True), deepcopy(result)))
        return result

    def record_calibrate(rows, scores, *args, **kwargs):
        assert not dev_started and len(fitted) == 3
        result = original_calibrate(rows, scores, *args, **kwargs)
        calibrated.append((list(rows), list(scores), deepcopy(result)))
        return result

    monkeypatch.setattr(diagnostic, "observe", record_observe)
    monkeypatch.setattr(diagnostic, "fit_terminal_readout", record_fit)
    monkeypatch.setattr(diagnostic, "calibrate_terminal_gate", record_calibrate)
    before = model.fingerprint()
    report = diagnostic.run_terminal_probe(model, documents)
    assert report["diagnostic_version"] == "2.0.5-terminal"
    assert report["protocol"]["not_acceptance"]
    assert not report["protocol"]["test_evaluated"] and not report["protocol"]["production_changed"]
    assert report["protocol"]["fit_train_index0"] == [0]
    assert report["protocol"]["calibration_train_index0"] == [1]
    assert len(observations) == 4
    for docs, mode, options, _ in observations:
        assert mode == "teacher_forcing"
        assert options["context_policy"] == "uniform"
        assert options["lambda_val"] == 0. and not options["use_depletion_bonus"]
        assert options["capture_dynamics"] and not options["detailed"]
        assert not options.get("use_oracle_concept", False) and not options.get("gold_replay", False)
    assert all(entry[0] is model.training_documents for entry in observations[:2])
    assert all(entry[0] is documents for entry in observations[2:])
    assert observations[0][2].get("state_noise", 0.) == observations[2][2].get("state_noise", 0.) == 0.
    assert observations[1][2]["state_noise"] == observations[3][2]["state_noise"] > 0.
    assert observations[1][2]["noise_seed"] != observations[3][2]["noise_seed"]
    clean = [r for r in report["training"]["clean"]["rows"] if r["document"] == 0]
    noisy = [r for r in report["training"]["noise"]["rows"] if r["document"] == 0]
    calibration = [r for r in report["training"]["clean"]["rows"] if r["document"] == 1]
    assert len(clean) == len(noisy) == len(model.training_documents[0]) + 1
    assert len(calibration) == len(model.training_documents[1]) + 1
    expected_fits = [("clean", clean + clean, True), ("noise", clean + noisy, True),
                     ("retrieval_only", clean + clean, False)]
    for (rows, include_h, saved), (name, expected_rows, expected_h) in zip(fitted, expected_fits):
        assert [id(r) for r in rows] == [id(r) for r in expected_rows]
        assert include_h is expected_h
        assert saved == report["heads"][name]
        assert saved["fit_rows"] == len(expected_rows)
        assert saved["fit_positive"] == 2
        assert saved["epochs"] == 300
        assert len(saved["weights"]) == (265 if include_h else 9)
        raw = np.asarray([diagnostic.terminal_features(r, include_h) for r in expected_rows])
        np.testing.assert_allclose(saved["mean"], raw.mean(axis=0), atol=1e-14)
    assert set(report["heads"]) == set(report["gates"]) == {"eos_mass", "clean", "noise", "retrieval_only"}
    for (rows, scores, saved), (name, head) in zip(calibrated, report["heads"].items()):
        assert [id(r) for r in rows] == [id(r) for r in calibration]
        assert scores == [diagnostic.terminal_score(r, head) for r in calibration]
        assert saved == report["gates"][name]
        assert saved["calibration_positive"] == 1 and saved["calibration_negative"] == len(calibration) - 1
        assert saved["calibration_fp"] == 0
    controls = {"baseline", "eos_mass", "clean", "noise", "retrieval_only"}
    assert set(report["runs"]) == set(report["metrics"]) == {"clean", "noise"}
    assert set(report["autonomous"]) == controls
    for condition, run in report["runs"].items():
        assert set(report["metrics"][condition]) == controls
        assert run["protocol"]["scorer_changes"] == {"lambda_m": 0., "beta_a": 0.}
        assert all("terminal" not in row for row in run["rows"])
        for name, metrics in report["metrics"][condition].items():
            head, gate = (None, None) if name == "baseline" else (report["heads"][name], report["gates"][name])
            assert metrics == diagnostic.terminal_probe_metrics(run, documents, head, gate)
            assert metrics["gold_positions"] == sum(len(doc) + 1 for doc in documents)
    for auto in report["autonomous"].values():
        assert auto["generation"]["budget"] == 128
        assert all(r["gold"] is None and r["gold_upos"] is None for r in auto["rows"])
        assert all("state_noise_l2" not in r for r in auto["rows"])
    decoder = diagnostic.TerminalDecoder(model, [], detailed=False, context_policy="uniform",
        capture_dynamics=True, lambda_val=0., use_depletion_bonus=False,
        terminal_head=report["heads"]["clean"], terminal_gate=report["gates"]["clean"])
    expected = decoder.run(None, "autonomous", state=ObservedState(model), max_steps=128,
                           oracle_boundary=False, oracle_concept=False, trace=False)
    auto = report["autonomous"]["clean"]
    assert auto["generation"] == expected
    assert [r["terminal"] for r in auto["rows"]] == [r["terminal"] for r in decoder.rows]
    assert len(fitted) == 3 and len(calibrated) == 4
    assert model.fingerprint() == before


@pytest.mark.parametrize("experiment,offset,count,message", [
    ("v2.0.6-consistency", 0, 16, "requires dev-offset=144"),
    ("v2.0.6-consistency", 80, 64, "requires dev-offset=144"),
    ("v2.0.6-consistency", 145, 1, "requires dev-offset=144"),
    ("v2.0.6-consistency", 144, 65, "Require 1 <= dev-count <= 64"),
    ("v2.0.6-consistency", 144, 64, "Run under tools/limited_run.py"),
    ("v2.0.5-terminal", 0, 16, "requires dev-offset=80"),
    ("v2.0.5-terminal", 16, 16, "requires dev-offset=80"),
    ("v2.0.5-terminal", 79, 1, "requires dev-offset=80"),
    ("v2.0.5-terminal", 81, 1, "requires dev-offset=80"),
    ("v2.0.5-terminal", 80, 0, "Require 1 <= dev-count <= 64"),
    ("v2.0.5-terminal", 80, 65, "Require 1 <= dev-count <= 64"),
    ("v2.0.5-terminal", 80, 1, "Run under tools/limited_run.py"),
    ("v2.0.5-terminal", 80, 64, "Run under tools/limited_run.py"),
    ("v2.0.4-dynamics", 80, 1, "dev-offset=16 is reserved"),
    ("v2.0.3", 80, 1, "dev-offset=16 is reserved"),
    ("collapse", 80, 1, "dev-offset=16 is reserved"),
])
def test_terminal_cli_reserves_slice_and_preserves_old_limits_before_io(monkeypatch, capsys, experiment, offset, count, message):
    def forbidden(*args, **kwargs):
        pytest.fail("Rejected terminal CLI arguments must not load, evaluate, hash or write artifacts")

    monkeypatch.setattr(diagnostic, "in_capped_job", lambda: False)
    monkeypatch.setattr(FrontierModel, "load", forbidden)
    monkeypatch.setattr(diagnostic, "load_cached_corpus", forbidden)
    monkeypatch.setattr(diagnostic, "digest", forbidden)
    monkeypatch.setattr(diagnostic, "run_terminal_probe", forbidden)
    with pytest.raises(SystemExit) as error:
        diagnostic.main(["--checkpoint", "unused.npz", "--output", "unused.json", "--experiment", experiment,
                         "--dev-offset", str(offset), "--dev-count", str(count)])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.fixture
def metadata_bank():
    # Two outgoing nodes, with a second member of the latter outside both E
    # topK and the context pool. Token.role remains its lexical default MOD.
    records = [
        Record(Token("cue", "cue", "NOUN"), "SUBJ", 0, "NONE", document=0, position=0),
        Record(Token("bank", "finance", "NOUN"), "PRED", 1, "NONE", document=0, position=1),
        Record(Token("cue", "cue", "NOUN"), "SUBJ", 0, "NONE", document=1, position=0),
        Record(Token("bank", "river", "NOUN"), "OBJ", 2, "BOUNDARY", document=1, position=1),
        Record(Token("bank", "river", "NOUN"), "OBJ", 2, "BOUNDARY", document=2, position=0),
        Record(Token("elsewhere", "elsewhere", "NOUN"), "MOD", 3, "NONE", document=3, position=0),
    ]
    keys = np.zeros((len(records), 128))
    keys[[0, 2], 0] = 1
    keys[1, 1] = 1
    keys[[3, 4], 1:3] = [.6, .8]
    keys[5, 2] = 1
    return Memory(keys, records, Config(index_backend="exact", index_iterations=1, k_mem=1,
                                       n_rare=100, gamma=math.log(2), lambda_r=.6, laplace=.25))


def test_metadata_empirical_episode_sums_joint_occurrences_not_marginals(metadata_bank):
    bank = metadata_bank
    ids, sims = np.array([5, 3, 1, 4]), np.array([1.0, .8, .6, .8])
    retrieval = bank.retrieve(bank.keys[1], force_exact=True)
    probabilities = bank._episode(ids, sims)
    retrieval = replace(retrieval, indices=ids, similarities=sims, p_e=probabilities,
                        probabilities=probabilities)
    baseline = ("bank", "SUBJ", NONE, "EOS")
    result = diagnostic.empirical_joint_metadata(bank, retrieval, baseline)
    weights = np.exp(bank.config.gamma * (sims - sims.max()))
    weights /= math.fsum(weights)
    expected = dict(zip(ids, weights))
    assert result["proposed"] == {"role": "OBJ", "concept": 2, "boundary": "BOUNDARY"}
    assert result["empirical_support"] == 3 and result["joint_support"] == 2
    assert result["empirical_mass"] == pytest.approx(sum(expected[i] for i in (1, 3, 4)))
    assert result["proposed_joint_mass"] == pytest.approx(expected[3] + expected[4])
    assert result["baseline_joint_mass"] == 0
    assert result["proposed_conditional_probability"] == pytest.approx(
        (expected[3] + expected[4]) / result["empirical_mass"])
    assert result["proposal_changed"] and result["fallback_reason"] is None
    assert result["smoothing_only_unattributed_mass"] == 0
    for record in result["contributing_records"]:
        assert record["sources"] == pytest.approx({"episodic": expected[record["index"]]})
        assert record["mass"] == pytest.approx(expected[record["index"]])
    assert result["mass_accounting_error"] == pytest.approx(0, abs=1e-15)
    json.dumps(result, allow_nan=False)


def test_metadata_joint_tie_uses_earliest_record_not_retrieval_order_or_token_role(metadata_bank):
    bank = metadata_bank
    retrieval = bank.retrieve(bank.keys[1], force_exact=True)
    for ids in (np.array([3, 1]), np.array([1, 3])):
        sims = np.zeros(2)
        probabilities = bank._episode(ids, sims)
        tied = replace(retrieval, indices=ids, similarities=sims, p_e=probabilities,
                       probabilities=probabilities)
        result = diagnostic.empirical_joint_metadata(bank, tied, ("bank", "MOD", NONE, "EOS"))
        assert result["proposed"] == {"role": "PRED", "concept": 1, "boundary": "NONE"}
        assert result["proposed_joint_mass"] == .5
        assert result["empirical_mass"] == 1
        assert [row["index"] for row in result["contributing_records"]] == [1, 3]
        assert bank.tokens["bank"].role == "MOD"
        assert bank.records[1].token.lemma != bank.records[3].token.lemma


@pytest.mark.parametrize("policy", ["uniform", "cosine", "bigram", "markov"])
def test_metadata_context_only_support_includes_records_outside_global_topk(pointer_bank, policy):
    memory = ContextMemory(pointer_bank, policy)
    memory.history = ["cue"]
    key = pointer_bank.keys[0]
    retrieval = memory.retrieve(key)
    assert 1 not in retrieval.indices and retrieval.p_e[0].get("next", 0) == 0
    result = diagnostic.empirical_joint_metadata(memory, retrieval, ("next", "MOD", NONE, "EOS"), key=key)
    alpha = 1.0 if policy == "markov" else .5
    assert result["proposed"] == {"role": "OBJ", "concept": 1, "boundary": "NONE"}
    assert result["empirical_support"] == 1
    assert result["empirical_mass"] == alpha == result["selected_word_mass"]
    assert result["contributing_records"][0]["sources"] == {"context": alpha}
    assert result["sources"]["episodic"]["support"] == result["sources"]["semantic"]["support"] == 0
    assert result["fallback_reason"] is None


@pytest.mark.parametrize("policy", ["uniform", "cosine", "bigram", "markov"])
def test_metadata_context_weights_use_all_matching_occurrences_and_actual_query(context_bank, policy):
    memory = ContextMemory(context_bank, policy)
    memory.history = ["lead", "cue", "tail"]
    key = 7 * context_bank.keys[3]
    retrieval = memory.retrieve(key)
    result = diagnostic.empirical_joint_metadata(memory, retrieval, ("near", "SUBJ", 1, "EOS"), key=key)
    ids = memory.query["candidate_ids"]
    sims = np.clip(context_bank.keys[ids] @ diagnostic._normalize(key), -1, 1)
    if policy in {"uniform", "markov"}:
        sims[:] = 0
    weights = np.exp(context_bank.config.gamma * (sims - sims.max()))
    expected = weights / math.fsum(weights) * memory.query["weight"]
    masses = {int(i): float(p) for i, p in zip(ids, expected) if context_bank.records[i].token.text == "near"}
    actual = {row["index"]: row["sources"]["context"] for row in result["contributing_records"]
              if "context" in row["sources"]}
    assert actual == pytest.approx(masses)
    assert result["sources"]["context"]["mass"] == pytest.approx(sum(masses.values()))
    assert result["mass_accounting_error"] == pytest.approx(0, abs=1e-15)


def test_metadata_overlap_sums_E_context_and_every_outgoing_semantic_member(metadata_bank):
    bank = metadata_bank
    memory = ContextMemory(bank, "uniform")
    memory.history = ["cue"]
    previous = int(bank.S.record_nodes[0])
    retrieval = memory.retrieve(bank.keys[1], previous_node=previous)
    assert retrieval.route == "pointer"
    assert retrieval.indices.tolist() == [1] and memory.query["candidate_ids"] == [1, 3]
    assert bank.S.record_nodes[3] == bank.S.record_nodes[4] != bank.S.record_nodes[1]
    result = diagnostic.empirical_joint_metadata(memory, retrieval, ("bank", "MOD", NONE, "EOS"),
                                                key=bank.keys[1], previous_node=previous)
    # V=3, laplace=.25, P(j|previous)=.5; node counts are 1 and 2.
    one, two = .3 * .5 / 1.75, .3 * .5 / 2.75
    rows = {row["index"]: row for row in result["contributing_records"]}
    assert set(rows) == {1, 3, 4}
    assert rows[1]["sources"] == pytest.approx({"episodic": .2, "context": .25, "semantic": one})
    assert rows[3]["sources"] == pytest.approx({"context": .25, "semantic": two})
    assert rows[4]["sources"] == pytest.approx({"semantic": two})
    assert rows[1]["mass"] == pytest.approx(.45 + one)
    assert result["empirical_mass"] == pytest.approx(.7 + one + 2 * two)
    assert result["smoothing_only_unattributed_mass"] == pytest.approx(.25 * (one + two))
    assert result["selected_word_mass"] == pytest.approx(result["empirical_mass"] + .25 * (one + two))
    assert result["semantic_word_normalizer"] == pytest.approx(1)
    assert result["base_word_normalizer"] == pytest.approx(1)
    assert result["mass_accounting_error"] == pytest.approx(0, abs=1e-15)
    json.dumps(result, allow_nan=False)


def test_metadata_semantic_joint_counts_all_members_not_just_node_representatives(metadata_bank):
    bank = metadata_bank
    bank.config = replace(bank.config, lambda_r=1.0)
    previous = int(bank.S.record_nodes[0])
    retrieval = bank.retrieve(bank.keys[1], previous_node=previous, force_exact=True)
    result = diagnostic.empirical_joint_metadata(bank, retrieval, ("bank", "PRED", 1, "NONE"),
                                                previous_node=previous)
    assert result["proposed"] == {"role": "OBJ", "concept": 2, "boundary": "BOUNDARY"}
    assert result["baseline_joint_mass"] == pytest.approx(.5 / 1.75)
    assert result["proposed_joint_mass"] == pytest.approx(2 * .5 / 2.75)
    assert result["sources"]["episodic"]["mass"] == 0
    assert result["sources"]["semantic"]["support"] == 3


@pytest.mark.parametrize("pointer", [False, True])
def test_metadata_no_record_support_and_smoothing_only_retain_baseline(metadata_bank, pointer):
    bank = metadata_bank
    previous = int(bank.S.record_nodes[0]) if pointer else None
    retrieval = bank.retrieve(bank.keys[1], previous_node=previous, force_exact=True)
    chosen = ("elsewhere", "SUBJ", NONE, "EOS")
    result = diagnostic.empirical_joint_metadata(bank, retrieval, chosen, previous_node=previous)
    assert result["proposed"] == result["baseline"] == {"role": "SUBJ", "concept": NONE, "boundary": "EOS"}
    assert result["empirical_mass"] == result["empirical_support"] == result["joint_support"] == 0
    assert result["contributing_records"] == [] and not result["proposal_changed"]
    assert result["proposed_conditional_probability"] is None
    assert result["fallback_reason"] == ("smoothing_only" if pointer else "no_record_support")
    smoothing = .6 * .25 * (.5 / 1.75 + .5 / 2.75) if pointer else 0
    assert result["smoothing_only_unattributed_mass"] == pytest.approx(smoothing)
    assert result["selected_word_mass"] == pytest.approx(smoothing)
    assert result["mass_accounting_error"] == pytest.approx(0, abs=1e-15)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("word", [None, "EOS", "BOUNDARY", "BOUNDARY_CANDIDATE"])
def test_metadata_reserved_synthetic_and_no_selection_are_explicit_fallbacks(metadata_bank, word):
    retrieval = metadata_bank.retrieve(metadata_bank.keys[1], force_exact=True)
    chosen = (word, "OBJ", 2, "NONE") if word is not None else None
    result = diagnostic.empirical_joint_metadata(metadata_bank, retrieval, chosen)
    assert result["proposed"] == result["baseline"]
    assert not result["proposal_changed"]
    assert result["fallback_reason"] == ("no_selection" if word is None else "reserved_or_synthetic_word")
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("policy", ["shadow", "joint"])
def test_metadata_policy_changes_only_selected_auxiliary_fields_after_eos_gate(model, monkeypatch, policy):
    state = ObservedState(model)
    fixed = model.memory.retrieve(state.key(), force_exact=True)
    # Force a baseline tuple with no selected-word evidence; do not alter word
    # probabilities, source weights or the stored training annotations.
    fixed = replace(fixed, probabilities=(fixed.probabilities[0], {"EOS": 1.0}, {NONE: 1.0}, {"EOS": 1.0}))
    monkeypatch.setattr(model.memory, "retrieve", lambda *args, **kwargs: fixed)
    plain = Decoder(model.memory, model.vectors, model.automaton, model.config, force_exact=True)
    expected, token, info = plain.step(state)
    before = causal_state_digest(state)
    observed = ObservedDecoder(model, model.training_documents[0], detailed=False, metadata_policy=policy)
    actual, actual_token, actual_info = observed.step(state)
    metadata = observed.rows[0]["metadata"]
    assert actual[0] == expected[0] != "EOS"
    assert actual_token is token and actual_info == info
    assert causal_state_digest(state) == before
    assert metadata["baseline"] == {"role": "EOS", "concept": NONE, "boundary": "EOS"}
    assert metadata["proposal_changed"]
    assert metadata["changed"] == (policy == "joint")
    assert metadata["fallback_reason"] is None
    assert info["diagnostics"]["invalid_eos_attempt"] == 1
    if policy == "shadow":
        assert actual == expected
    else:
        assert actual[1:] == tuple(metadata["proposed"][key] for key in ("role", "concept", "boundary"))
        assert actual != expected
    json.dumps(metadata, allow_nan=False)


@pytest.mark.parametrize("mode", ["teacher_forcing", "autonomous"])
@pytest.mark.parametrize("context_policy", [None, "cosine"])
def test_metadata_shadow_preserves_words_scores_dynamics_and_full_state(model, mode, context_policy):
    document = model.training_documents[0]
    common = dict(detailed=False, context_policy=context_policy, capture_dynamics=True)
    baseline, shadow = [ObservedDecoder(model, document, metadata_policy=policy, **common)
                        for policy in ("independent", "shadow")]
    states = [ObservedState(model), ObservedState(model)]
    before = model.fingerprint()
    outputs = [decoder.run(document, mode, oracle_boundary=False, oracle_concept=False,
                           max_steps=5, state=state, trace=True)
               for decoder, state in zip((baseline, shadow), states)]
    assert outputs[0] == outputs[1]
    assert state_payload(states[0]) == state_payload(states[1])
    assert states[0].measurements == states[1].measurements
    assert len(baseline.rows) == len(shadow.rows)
    for left, right in zip(baseline.rows, shadow.rows):
        assert {key: value for key, value in right.items() if key != "metadata"} == left
        assert right["metadata"]["policy"] == "shadow" and not right["metadata"]["changed"]
    assert model.fingerprint() == before


def test_metadata_default_independent_is_bitwise_observational_without_joint_work(model, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Independent policy must not collect joint evidence")

    monkeypatch.setattr(diagnostic, "empirical_joint_metadata", forbidden)
    document = model.training_documents[0]
    config = model.config
    expected = Decoder(model.memory, model.vectors, model.automaton, config, force_exact=True).run(
        document, "autonomous", oracle_boundary=False, max_steps=4, state=State(model.vectors, model.automaton, config))
    observed = ObservedDecoder(model, document)
    actual = observed.run(document, "autonomous", oracle_boundary=False, max_steps=4, state=ObservedState(model))
    assert actual == expected
    default = observe(model, [document], "autonomous", detailed=False, oracle_boundary=False, max_steps=4)
    explicit = observe(model, [document], "autonomous", detailed=False, oracle_boundary=False, max_steps=4,
                       metadata_policy="independent")
    assert default == explicit
    assert all("metadata" not in row for row in default["rows"])


@pytest.mark.parametrize("policy", ["shadow", "joint"])
def test_metadata_observe_never_uses_eval_annotations_future_words_or_document_length(model, policy):
    original = model.training_documents[0]
    unrelated = [Token("unseen-future", "invented", "ADJ", "amod", 0, "REL")]
    common = dict(detailed=False, oracle_boundary=False, max_steps=5,
                  context_policy="cosine", metadata_policy=policy)
    before = model.fingerprint()
    left = observe(model, [original], "autonomous", **common)
    right = observe(model, [unrelated], "autonomous", **common)
    assert left["transitions"] == right["transitions"]
    for name in ("predictions", "steps", "termination"):
        assert left["documents"][0][name] == right["documents"][0][name]
    assert left["protocol"]["metadata_policy"] == policy
    assert left["protocol"]["concept_input"] == ("memory_vote" if policy == "shadow" else "selected_word_empirical_joint")
    assert len(left["rows"]) == len(right["rows"])
    predictions = left["documents"][0]["predictions"]
    for a, b in zip(left["rows"], right["rows"]):
        for field in ("metadata", "top3", "causal_state_sha256", "prediction", "concept_vote", "boundary_vote"):
            assert a[field] == b[field]
        position = a["position"]
        assert a["context"]["history"] == b["context"]["history"] == [
            prediction[0] for prediction in predictions[max(0, position - 3):position]]
    assert model.fingerprint() == before
    json.dumps([row["metadata"] for row in left["rows"]], allow_nan=False)


def test_metadata_joint_keeps_length_guard_and_no_candidate_eos_rejection(model):
    baseline = ObservedDecoder(model, [], detailed=False)
    joint = ObservedDecoder(model, [], detailed=False, metadata_policy="joint")
    state = ObservedState(model)
    state.length = model.config.l_max
    expected = baseline.step(state)
    actual = joint.step(state)
    assert actual[0] == expected[0] == ("BOUNDARY_CANDIDATE", "BOUNDARY", NONE, "BOUNDARY")
    assert actual[2]["scores"] == expected[2]["scores"]
    assert actual[2]["diagnostics"] == expected[2]["diagnostics"]
    assert joint.rows[-1]["metadata"]["fallback_reason"] == "reserved_or_synthetic_word"
    blocked = ObservedDecoder(model, [], detailed=False, context_policy="markov", metadata_policy="joint")
    blocked.memory.history = ["."]
    chosen, token, info = blocked.step(ObservedState(model))
    assert chosen is token is None
    assert info["diagnostics"]["invalid_eos_attempt"] == 1
    assert blocked.rows[-1]["metadata"]["fallback_reason"] == "no_selection"


@pytest.mark.parametrize("policy", [None, True, "JOINT", "lexical", []])
def test_metadata_rejects_unknown_policy_before_observation(model, policy):
    with pytest.raises(ValueError, match="metadata_policy"):
        ObservedDecoder(model, [], metadata_policy=policy)
    with pytest.raises(ValueError, match="metadata_policy"):
        observe(model, [], "autonomous", metadata_policy=policy)


@pytest.mark.parametrize("policy", ["shadow", "joint"])
@pytest.mark.parametrize("bonus", [0.0, 5.0])
def test_metadata_rejects_pointer_bonus_instead_of_omitting_its_weight(model, policy, bonus):
    with pytest.raises(ValueError, match="pointer_bonus"):
        ObservedDecoder(model, [], detailed=False, pointer_bonus=bonus, metadata_policy=policy)
    with pytest.raises(ValueError, match="pointer_bonus"):
        observe(model, model.training_documents, "teacher_forcing", detailed=False,
                pointer_bonus=bonus, metadata_policy=policy)
    proxy = PointerMemory(model.memory, bonus)
    retrieval = proxy.retrieve(State(model.vectors, model.automaton).key())
    with pytest.raises(ValueError, match="pointer_bonus"):
        diagnostic.empirical_joint_metadata(proxy, retrieval, retrieval.prediction)


def test_metadata_pointer_requires_complete_semantic_provenance(metadata_bank):
    previous = int(metadata_bank.S.record_nodes[0])
    retrieval = metadata_bank.retrieve(metadata_bank.keys[1], previous_node=previous, force_exact=True)
    assert retrieval.route == "pointer"
    with pytest.raises(ValueError, match="previous-node"):
        diagnostic.empirical_joint_metadata(metadata_bank, retrieval, retrieval.prediction)
    with pytest.raises(ValueError, match="p_s"):
        diagnostic.empirical_joint_metadata(metadata_bank, replace(retrieval, p_s=None), retrieval.prediction,
                                            previous_node=previous)


def _context_tuning_gate(*, bias=0.0, slope=0.0):
    return {"kind": "adaptive", "features": list(diagnostic.CONTEXT_GATE_FEATURES),
            "mean": [0.0] * 9, "scale": [1.0] * 9,
            "weights": [slope, *([0.0] * 8), bias]}


def _context_tuning_rows(count=120):
    return [{"gold": "EOS" if i % 3 == 0 else "word", "gold_in_train_vocabulary": True,
             "context": {"candidate_count": 2,
                         "gate_features": [float(1 + 2 * (i % 2)), math.log(3), math.log(2),
                                           .4, .8, .6, .7, 0.0, .9],
                         "gold_base_mass": .05 if i % 2 else .95,
                         "gold_context_mass": .95 if i % 2 else .05}}
            for i in range(count)]


@pytest.mark.parametrize("query_row", [0, 1])
@pytest.mark.parametrize("history", [[], ["cue"]])
def test_context_gate_default_half_is_bit_identical_to_legacy_memory(pointer_bank, query_row, history):
    before = pointer_bank.fingerprint()
    previous = int(pointer_bank.S.record_nodes[0])
    legacy = ContextMemory(pointer_bank, "uniform")
    explicit = ContextMemory(pointer_bank, "uniform", gate={"kind": "constant", "alpha": .5})
    legacy.history = list(history)
    explicit.history = list(history)
    left = legacy.retrieve(pointer_bank.keys[query_row], previous_node=previous)
    right = explicit.retrieve(pointer_bank.keys[query_row], previous_node=previous)
    for field in fields(left):
        a, b = getattr(left, field.name), getattr(right, field.name)
        if isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        else:
            assert a == b, field.name
    # Order matters for deterministic tie-breaking, not just dictionary equality.
    assert list(left.probabilities[0].items()) == list(right.probabilities[0].items())
    assert legacy.query == {k: v for k, v in explicit.query.items() if k != "gate_features"}
    assert pointer_bank.fingerprint() == before


@pytest.mark.parametrize("mode", ["teacher_forcing", "autonomous"])
def test_context_gate_default_half_is_bit_identical_through_observe(model, mode):
    before = model.fingerprint()
    common = dict(detailed=False, context_policy="uniform", lambda_val=0.,
                  use_depletion_bonus=False, oracle_boundary=False, max_steps=5)
    legacy = observe(model, model.training_documents, mode, **common)
    explicit = observe(model, model.training_documents, mode,
                       context_gate={"kind": "constant", "alpha": .5}, **common)
    reduced = deepcopy(explicit)
    for row in reduced["rows"]:
        for key in ("gate_features", "gold_base_mass", "gold_context_mass"):
            row["context"].pop(key)
    reduced["protocol"].pop("context_gate")
    assert reduced == legacy
    assert model.fingerprint() == before


@pytest.mark.parametrize("history,order,ids", [
    ([], 0, ()), (["cue"], 1, (2, 6, 17, 24)),
    (["lead", "cue"], 2, (2, 6, 17)),
    (["lead", "cue", "tail"], 3, (3, 7, 18)),
])
def test_context_gate_features_are_exactly_nine_causal_support_statistics(context_bank, history, order, ids):
    assert diagnostic.CONTEXT_GATE_FEATURES == (
        "order", "log_occurrences", "log_documents", "context_entropy", "context_top_mass",
        "base_entropy", "base_top_mass", "same_winner", "nearest_cosine")
    memory = ContextMemory(context_bank, "uniform", gate={"kind": "constant", "alpha": .5})
    memory.history = history
    key = context_bank.keys[3]
    base = context_bank.retrieve(key, force_exact=True)
    memory.retrieve(key)
    assert memory.query["candidate_ids"] == list(ids)
    pc = memory.context_probabilities
    pb = base.probabilities[0]
    entropy_of = lambda p: -math.fsum(value * math.log(value) for value in p.values() if value > 0)
    expected = [float(order), math.log1p(len(ids)),
                math.log1p(len({context_bank.records[i].document for i in ids})),
                entropy_of(pc), max(pc.values(), default=0.), entropy_of(pb), max(pb.values()),
                float(bool(pc) and max(pc, key=pc.get) == base.prediction[0]), float(base.similarities[0])]
    assert memory.query["gate_features"] == pytest.approx(expected)
    assert diagnostic.context_gate_features(context_bank, base, order, ids, pc) == pytest.approx(expected)
    assert len(expected) == 9 and np.isfinite(expected).all()
    if pc:
        same_winner = replace(base, prediction=(max(pc, key=pc.get), *base.prediction[1:]))
        assert diagnostic.context_gate_features(context_bank, same_winner, order, ids, pc)[7] == 1.
    opposite = replace(base, similarities=np.full_like(base.similarities, -.3))
    changed = diagnostic.context_gate_features(context_bank, opposite, order, ids, pc)
    assert changed[:8] == expected[:8] and changed[8] == pytest.approx(-.3)


@pytest.mark.parametrize("logit", [-1000., -2., 0., 2., 1000.])
def test_context_gate_standardization_logistic_formula_and_strict_bounds(logit):
    gate = _context_tuning_gate(bias=logit - 2.)
    gate["mean"] = list(np.arange(9, dtype=float))
    gate["scale"] = [2.] * 9
    gate["weights"][0] = 1.
    features = (np.asarray(gate["mean"]) + 4.).tolist()
    diagnostic.validate_context_gate(gate)
    weight = diagnostic.context_gate_weight(features, gate)
    sigmoid = (1 / (1 + math.exp(-logit)) if logit >= 0
               else math.exp(logit) / (1 + math.exp(logit)))
    assert weight == pytest.approx(.05 + .9 * sigmoid)
    assert math.isfinite(weight)
    assert .05 <= weight <= .95


@pytest.mark.parametrize("alpha", [.05, .25, .5, .75, .95])
def test_context_gate_constant_weight_is_exact_and_does_not_read_features(alpha):
    gate = {"kind": "constant", "alpha": alpha}
    diagnostic.validate_context_gate(gate)
    assert diagnostic.context_gate_weight(object(), gate) == alpha


@pytest.mark.parametrize("query_row", [0, 1])
@pytest.mark.parametrize("kind", ["low", "high", "adaptive"])
def test_context_gate_normalizes_only_words_and_preserves_auxiliary_object_identity(
        pointer_bank, monkeypatch, query_row, kind):
    before = pointer_bank.fingerprint()
    previous = int(pointer_bank.S.record_nodes[0])
    key = pointer_bank.keys[query_row]
    base = pointer_bank.retrieve(key, previous_node=previous, use_semantic=True, force_exact=True)
    assert base.route == ("pointer" if query_row else "global")
    calls = []

    def retrieve(query, previous_node=None, use_semantic=None, force_exact=False):
        np.testing.assert_array_equal(query, key)
        calls.append((previous_node, use_semantic, force_exact))
        return base

    monkeypatch.setattr(pointer_bank, "retrieve", retrieve)
    gate = (_context_tuning_gate(bias=-.4, slope=.8) if kind == "adaptive" else
            {"kind": "constant", "alpha": .05 if kind == "low" else .95})
    memory = ContextMemory(pointer_bank, "uniform", gate=gate)
    memory.history = ["cue"]
    result = memory.retrieve(key, previous_node=previous, use_semantic=True)
    assert calls == [(previous, True, True)]
    assert memory.context_probabilities == {"next": 1.0}
    alpha = diagnostic.context_gate_weight(memory.query["gate_features"], gate)
    assert memory.query["weight"] == alpha
    expected = {word: (1 - alpha) * base.probabilities[0].get(word, 0.) + alpha * (word == "next")
                for word in set(base.probabilities[0]) | {"next"}}
    assert result.probabilities[0] == expected
    assert math.fsum(result.probabilities[0].values()) == pytest.approx(1.)
    assert all(p >= 0 for p in result.probabilities[0].values())
    assert result.prediction == tuple(max(p, key=p.get) for p in result.probabilities)
    assert result.prediction[1:] == base.prediction[1:]
    for actual, original in zip(result.probabilities[1:], base.probabilities[1:]):
        assert actual is original
    for field in fields(base):
        if field.name not in {"probabilities", "prediction"}:
            assert getattr(result, field.name) is getattr(base, field.name), field.name
    assert pointer_bank.fingerprint() == before


@pytest.mark.parametrize("history", [[], ["unseen-suffix"]])
@pytest.mark.parametrize("query_row", [0, 1])
def test_context_gate_no_candidates_bypasses_gate_and_returns_original_E_S(
        pointer_bank, monkeypatch, history, query_row):
    previous = int(pointer_bank.S.record_nodes[0])
    key = pointer_bank.keys[query_row]
    base = pointer_bank.retrieve(key, previous_node=previous, force_exact=True)
    monkeypatch.setattr(pointer_bank, "retrieve", lambda *args, **kwargs: base)

    def forbidden(*args, **kwargs):
        pytest.fail("No context must bypass the gate, not merely multiply its result by zero")

    monkeypatch.setattr(diagnostic, "context_gate_weight", forbidden)
    memory = ContextMemory(pointer_bank, "uniform", gate=_context_tuning_gate(bias=1000.))
    memory.history = history
    assert memory.retrieve(key, previous_node=previous) is base
    assert memory.query["weight"] == memory.query["candidate_count"] == memory.query["order"] == 0
    assert memory.query["fallback_kind"] == "original_E_S"
    assert memory.query["global_fallback"]
    assert memory.context_probabilities == {}
    assert memory.base_probabilities is base.probabilities[0]
    assert len(memory.query["gate_features"]) == 9


def test_context_gate_teacher_features_never_read_current_gold_future_or_document_length(model):
    dogs, sing, punctuation = model.training_documents[0]
    documents = [[dogs, sing, punctuation],
                 [dogs, Token("unseen-label", "invented", "ADJ", "amod", 99, "OBJ")]]
    gate = _context_tuning_gate(bias=-.2, slope=.6)
    decoders = [ObservedDecoder(model, doc, detailed=False, context_policy="uniform", context_gate=gate)
                for doc in documents]
    states = [State(model.vectors, model.automaton, model.config) for _ in documents]
    previous = [None, None]
    for position in range(2):
        outputs = [decoder.step(state, node) for decoder, state, node in zip(decoders, states, previous)]
        left, right = (decoder.rows[-1] for decoder in decoders)
        assert left["context"]["gate_features"] == right["context"]["gate_features"]
        assert left["context"]["weight"] == right["context"]["weight"]
        assert outputs[0][0] == outputs[1][0]
        assert outputs[0][2]["scores"] == outputs[1][2]["scores"]
        assert outputs[0][2]["retrieval"].probabilities == outputs[1][2]["retrieval"].probabilities
        if position == 0:
            for i, (state, output) in enumerate(zip(states, outputs)):
                chosen, _, info = output
                state.advance(dogs, predicted_role=chosen[1], predicted_concept=chosen[2], boundary=False)
                state.last_word = dogs.text
                previous[i] = info["retrieval"].node
        else:
            assert left["gold"] == "sing" and right["gold"] == "unseen-label"
            assert left["context"]["gold_context_mass"] == 1.
            assert right["context"]["gold_base_mass"] == right["context"]["gold_context_mass"] == 0.
            assert left["context"]["history"] == right["context"]["history"] == ["Dogs"]


def test_context_gate_autonomous_trajectory_is_independent_of_gold_labels(model):
    gate = _context_tuning_gate(bias=.1, slope=.4)
    common = dict(detailed=False, context_policy="uniform", context_gate=gate,
                  oracle_boundary=False, max_steps=5, lambda_val=0., use_depletion_bonus=False)
    left = observe(model, [model.training_documents[0]], "autonomous", **common)
    right = observe(model, [[Token("unseen", "unseen", "ADJ", role="OBJ")]], "autonomous", **common)
    assert left["documents"][0]["predictions"] == right["documents"][0]["predictions"]
    assert left["documents"][0]["termination"] == right["documents"][0]["termination"]
    assert left["transitions"] == right["transitions"]
    assert len(left["rows"]) == len(right["rows"])
    labels = {"oracle_support", "gold_base_mass", "gold_context_mass"}
    for a, b in zip(left["rows"], right["rows"]):
        assert {k: v for k, v in a["context"].items() if k not in labels} == {
            k: v for k, v in b["context"].items() if k not in labels}
        for key in ("prediction", "top3", "causal_state_sha256", "boundary_vote", "eos_blocked"):
            assert a[key] == b[key], key


@pytest.mark.parametrize("bad", [
    None, [], {"kind": "unknown"}, {"kind": "constant"},
    *({"kind": "constant", "alpha": alpha} for alpha in (True, "0.5", None, -.1, 0., 1., float("nan"), float("inf"))),
    {"kind": "adaptive"},
    *({"kind": "adaptive", "features": list(diagnostic.CONTEXT_GATE_FEATURES),
       "mean": [0.] * 9, "scale": [1.] * 9, "weights": [0.] * 10, field: value}
      for field, value in (("mean", [0.] * 8), ("mean", [[0.] * 9]), ("mean", [float("nan")] * 9),
                           ("scale", [0.] * 9), ("scale", [-1.] * 9), ("scale", [float("inf")] * 9),
                           ("weights", [0.] * 9), ("weights", [float("nan")] * 10),
                           ("weights", ["not-a-number"] * 10),
                           ("features", list(reversed(diagnostic.CONTEXT_GATE_FEATURES))))),
])
def test_context_gate_validation_rejects_malformed_schema_and_parameters(bad):
    with pytest.raises(ValueError, match="context_gate"):
        diagnostic.validate_context_gate(bad)


@pytest.mark.parametrize("field", ["mean", "scale", "weights"])
def test_context_gate_validated_numeric_strings_are_either_rejected_or_directly_usable(field):
    gate = _context_tuning_gate(bias=.2, slope=.4)
    features = [1.] * 9
    expected = diagnostic.context_gate_weight(features, gate)
    gate[field] = [str(value) for value in gate[field]]
    try:
        diagnostic.validate_context_gate(gate)
    except ValueError:
        return
    assert diagnostic.context_gate_weight(features, gate) == pytest.approx(expected)


@pytest.mark.parametrize("policy", [None, "cosine", "bigram", "markov"])
def test_context_gate_requires_uniform_policy_before_retrieval(model, monkeypatch, policy):
    def forbidden(*args, **kwargs):
        pytest.fail("An incompatible context gate must be rejected before retrieval")

    monkeypatch.setattr(model.memory, "retrieve", forbidden)
    gate = {"kind": "constant", "alpha": .5}
    if policy is not None:
        with pytest.raises(ValueError, match="uniform"):
            ContextMemory(model.memory, policy, gate=gate)
    with pytest.raises(ValueError, match="uniform"):
        ObservedDecoder(model, [], detailed=False, context_policy=policy, context_gate=gate)
    with pytest.raises(ValueError, match="uniform"):
        observe(model, model.training_documents, "teacher_forcing", detailed=False,
                context_policy=policy, context_gate=gate)


@pytest.mark.parametrize("epochs", [0, 1, 60])
def test_context_gate_fit_matches_local_supported_NLL_L2_and_backtracking(epochs):
    rows = _context_tuning_rows(40)
    before = deepcopy(rows)
    l2 = .07
    gate = diagnostic.fit_context_gate(rows, epochs=epochs, l2=l2)
    diagnostic.validate_context_gate(gate)
    raw = np.asarray([r["context"]["gate_features"] for r in rows])
    mean, scale = raw.mean(axis=0), raw.std(axis=0)
    scale[scale < 1e-8] = 1.
    np.testing.assert_array_equal(gate["mean"], mean)
    np.testing.assert_array_equal(gate["scale"], scale)
    assert gate["fit_rows"] == len(rows)
    assert gate["epochs_budget"] == epochs and gate["l2"] == l2
    assert 0 <= gate["epochs_completed"] <= epochs
    assert len(gate["losses"]) == gate["epochs_completed"] + 1
    assert np.isfinite(gate["losses"]).all()
    assert all(b <= a for a, b in zip(gate["losses"], gate["losses"][1:]))
    assert gate["losses"][0] == pytest.approx(-math.log(.5))
    nll = diagnostic.context_gate_likelihood(rows, gate)["all"]["conditional_supported_nll"]
    regularizer = .5 * l2 * sum(w * w for w in gate["weights"][:-1])
    assert gate["losses"][-1] == pytest.approx(nll + regularizer)
    if epochs == 0:
        assert gate["weights"] == [0.] * 10
    elif epochs == 1:
        design = np.column_stack(((raw - mean) / scale, np.ones(len(rows))))
        delta = np.asarray([r["context"]["gold_context_mass"] - r["context"]["gold_base_mass"] for r in rows])
        gradient = design.T @ (-.9 * .25 * delta / .5) / len(rows)
        # This small, well-conditioned example accepts the first unit step.
        np.testing.assert_allclose(gate["weights"], -gradient, atol=1e-14)
    else:
        assert nll < -math.log(.5) - .2
    assert rows == before


def test_context_gate_fit_reproducibility_and_shuffled_alignment_phantom_control():
    rows = _context_tuning_rows()
    before = deepcopy(rows)
    fitted = diagnostic.fit_context_gate(rows)
    shuffled = diagnostic.fit_context_gate(rows, shuffle_seed=1)
    assert fitted == diagnostic.fit_context_gate(rows)
    assert shuffled == diagnostic.fit_context_gate(rows, shuffle_seed=1)
    assert fitted["shuffle_seed"] is None and shuffled["shuffle_seed"] == 1
    assert fitted["epochs_budget"] == shuffled["epochs_budget"] == 300
    assert fitted["l2"] == shuffled["l2"] == .01
    np.testing.assert_allclose(fitted["mean"], shuffled["mean"], atol=1e-14)
    np.testing.assert_allclose(fitted["scale"], shuffled["scale"], atol=1e-14)
    baseline = diagnostic.context_gate_likelihood(rows, {"kind": "constant", "alpha": .5})["all"]
    aligned = diagnostic.context_gate_likelihood(rows, fitted)["all"]["conditional_supported_nll"]
    phantom = diagnostic.context_gate_likelihood(rows, shuffled)["all"]["conditional_supported_nll"]
    assert aligned < baseline["conditional_supported_nll"] - .2
    assert aligned < phantom - .15
    low, high = (diagnostic.context_gate_weight(row["context"]["gate_features"], fitted) for row in rows[:2])
    assert high - low > .5
    assert rows == before


def test_context_gate_fit_scaler_uses_only_supported_labelled_training_candidates():
    rows = _context_tuning_rows(20)
    excluded = [
        {"gold": None, "context": {}},
        {"gold": "word", "context": {"candidate_count": 0, "gold_base_mass": .8,
                                      "gold_context_mass": 0., "gate_features": [1e90] * 9}},
        {"gold": "absent", "context": {"candidate_count": 4, "gold_base_mass": 0.,
                                        "gold_context_mass": 0., "gate_features": [-1e90] * 9}},
    ]
    gate = diagnostic.fit_context_gate(rows, epochs=10)
    assert diagnostic.fit_context_gate(rows + excluded, epochs=10) == gate
    before = deepcopy(gate)
    evaluation = deepcopy(rows)
    for row in evaluation:
        row["context"]["gate_features"] = [100.] * 9
    diagnostic.context_gate_likelihood(evaluation, gate)
    assert gate == before  # Calibration/dev cannot refit or update the scaler.


@pytest.mark.parametrize("reason", ["empty", "unlabelled", "no_context", "unsupported"])
def test_context_gate_fit_rejects_absence_of_eligible_targets(reason):
    rows = _context_tuning_rows(2)
    if reason == "empty":
        rows = []
    for row in rows:
        if reason == "unlabelled":
            row["gold"] = None
        elif reason == "no_context":
            row["context"]["candidate_count"] = 0
        elif reason == "unsupported":
            row["context"]["gold_base_mass"] = row["context"]["gold_context_mass"] = 0.
    with pytest.raises(ValueError, match="supported training targets"):
        diagnostic.fit_context_gate(rows)


@pytest.mark.parametrize("unsupported_gold", ["word", "EOS"])
@pytest.mark.parametrize("alpha", [.05, .5, .95])
def test_context_gate_likelihood_reports_true_infinite_NLL_without_probability_floor(unsupported_gold, alpha):
    rows = [
        {"gold": "word", "gold_in_train_vocabulary": True,
         "context": {"candidate_count": 1, "gate_features": [0.] * 9,
                     "gold_base_mass": 1e-240, "gold_context_mass": 0.}},
        {"gold": "EOS", "gold_in_train_vocabulary": True,
         "context": {"candidate_count": 0, "gold_base_mass": .2, "gold_context_mass": 0.}},
        {"gold": unsupported_gold, "gold_in_train_vocabulary": unsupported_gold == "EOS",
         "context": {"candidate_count": 1, "gate_features": [0.] * 9,
                                                "gold_base_mass": 0., "gold_context_mass": 0.}},
        {"gold": None, "context": {}},
    ]
    gate = {"kind": "constant", "alpha": alpha}
    before = deepcopy(rows)
    result = diagnostic.context_gate_likelihood(rows, gate)
    masses = {"non_EOS": (1 - alpha) * 1e-240, "EOS": .2}
    all_targets = result["all"]
    assert (all_targets["observed_targets"], all_targets["supported"], all_targets["zero_mass"]) == (3, 2, 1)
    assert all_targets["full_nll"] is None and all_targets["full_nll_is_infinite"]
    assert all_targets["out_of_vocabulary"] == int(unsupported_gold != "EOS")
    assert all_targets["in_vocabulary_zero_mass"] == int(unsupported_gold == "EOS")
    assert all_targets["conditional_supported_nll"] == pytest.approx(
        -(math.log(masses["non_EOS"]) + math.log(.2)) / 2)
    for group, mass in masses.items():
        infinite = (unsupported_gold == "EOS") == (group == "EOS")
        assert result[group]["supported"] == 1
        assert result[group]["zero_mass"] == int(infinite)
        assert result[group]["observed_targets"] == 1 + int(infinite)
        assert result[group]["conditional_supported_nll"] == pytest.approx(-math.log(mass))
        assert result[group]["full_nll_is_infinite"] is infinite
        if infinite:
            assert result[group]["full_nll"] is None
        else:
            assert result[group]["full_nll"] == pytest.approx(-math.log(mass))
    assert all_targets["alpha"] == diagnostic.distribution([alpha, 0., alpha])
    unsupported_only = diagnostic.context_gate_likelihood([rows[2]], gate)["all"]
    assert unsupported_only["conditional_supported_nll"] is None
    assert unsupported_only["full_nll_is_infinite"] and unsupported_only["zero_mass"] == 1
    json.dumps(result, allow_nan=False)
    assert rows == before


@pytest.mark.parametrize("left,right", [
    ("bank", "fit"), ("bank", "calibration"), ("bank", "dev"),
    ("fit", "calibration"), ("fit", "dev"), ("calibration", "dev"),
])
def test_context_tuning_rejects_every_surface_overlap_before_observation(monkeypatch, left, right):
    groups = {name: [[Token(name, name, "NOUN")]] for name in ("bank", "fit", "calibration", "dev")}
    groups[right] = [[replace(token, lemma="different", upos="ADJ", role="OBJ") for token in groups[left][0]]]

    class UntouchedModel:
        training_documents = groups["bank"]

        def __getattr__(self, name):
            pytest.fail(f"Overlap validation touched model.{name}")

    def forbidden(*args, **kwargs):
        pytest.fail("Overlapping splits must fail before observations, fitting or generation")

    for name in ("observe", "fit_context_gate", "ObservedDecoder"):
        monkeypatch.setattr(diagnostic, name, forbidden)
    with pytest.raises(ValueError, match="Exact surface document overlap"):
        diagnostic.run_context_tuning_probe(UntouchedModel(), groups["fit"], groups["calibration"], groups["dev"])


@pytest.mark.parametrize("empty", ["bank", "fit", "calibration", "dev"])
def test_context_tuning_rejects_empty_splits_before_model_use(monkeypatch, empty):
    groups = {name: [[Token(name, name, "NOUN")]] for name in ("bank", "fit", "calibration", "dev")}
    groups[empty] = []

    class UntouchedModel:
        training_documents = groups["bank"]

        def __getattr__(self, name):
            pytest.fail(f"Empty-split validation touched model.{name}")

    monkeypatch.setattr(diagnostic, "observe", lambda *a, **k: pytest.fail("Observed an empty split"))
    with pytest.raises(ValueError, match="nonempty"):
        diagnostic.run_context_tuning_probe(UntouchedModel(), groups["fit"], groups["calibration"], groups["dev"])


@pytest.mark.parametrize("winner_name", ["adaptive", "constant_0.25", "tie"])
def test_context_tuning_tiny_runner_selects_on_calibration_before_dev_and_runs_real_autonomy(
        model, monkeypatch, winner_name):
    dogs, sing, punctuation = model.training_documents[0]
    birds = model.training_documents[1][0]
    fit_docs, calibration_docs, dev_docs = [[dogs, sing]], [[birds, sing, punctuation]], [[dogs, sing, punctuation, birds]]
    original_observe, original_fit = diagnostic.observe, diagnostic.fit_context_gate
    original_likelihood, original_run = diagnostic.context_gate_likelihood, ObservedDecoder.run
    observations, fits, scored, comparisons, autonomous = [], [], [], [], []
    dev_started = False

    class CalibrationScore(float):
        def __lt__(self, other):
            assert not dev_started, "Gate selection read calibration scores after dev began"
            comparisons.append((float(self), float(other)))
            return super().__lt__(other)

    def forbidden(*args, **kwargs):
        pytest.fail("Context tuning must not train the core or introduce legacy/EOS score interventions")

    monkeypatch.setattr(model, "fit", forbidden)
    monkeypatch.setattr(model.automaton, "fit", forbidden)
    monkeypatch.setattr(diagnostic, "score_variants", forbidden)

    def traced_observe(owner, docs, mode, **options):
        nonlocal dev_started
        assert owner is model and mode == "teacher_forcing"
        if docs is dev_docs:
            assert len(fits) == 2 and len(scored) == 6 and len(comparisons) == 9
            dev_started = True
        else:
            assert not dev_started
            assert docs is (fit_docs if not observations else calibration_docs)
            assert options["context_gate"] == {"kind": "constant", "alpha": .5}
        result = original_observe(owner, docs, mode, **options)
        observations.append((docs, options, result))
        return result

    def traced_fit(rows, **options):
        assert not dev_started
        assert rows is observations[0][2]["rows"]
        gate = original_fit(rows, epochs=8, **options)
        fits.append((dict(options), deepcopy(gate)))
        return gate

    def traced_likelihood(rows, gate):
        result = original_likelihood(rows, gate)
        if rows is observations[1][2]["rows"]:
            assert not dev_started and len(fits) == 2
            name = "adaptive" if gate["kind"] == "adaptive" else f"constant_{gate['alpha']:g}"
            scored.append(name)
            result["all"]["conditional_supported_nll"] = CalibrationScore(
                1. if winner_name == "tie" else 0. if name == winner_name else
                .5 if name == "constant_0.25" else 2.)
        return result

    def traced_run(decoder, document=None, mode="teacher_forcing", **options):
        if mode == "autonomous":
            assert dev_started and len(scored) == 6
            assert document is None and len(decoder.document) == 1
            assert options["oracle_boundary"] is options["oracle_concept"] is False
            assert options["max_steps"] == 128 and options["trace"] is False
            assert decoder.metadata_policy == "independent"
            assert decoder.config == replace(model.config, lambda_m=0., beta_a=0.)
            autonomous.append(deepcopy(decoder.memory.gate))
        return original_run(decoder, document, mode, **options)

    monkeypatch.setattr(diagnostic, "observe", traced_observe)
    monkeypatch.setattr(diagnostic, "fit_context_gate", traced_fit)
    monkeypatch.setattr(diagnostic, "context_gate_likelihood", traced_likelihood)
    monkeypatch.setattr(ObservedDecoder, "run", traced_run)
    before, bank_before = model.fingerprint(), model.memory.fingerprint()
    report = diagnostic.run_context_tuning_probe(model, fit_docs, calibration_docs, dev_docs)
    selected = "constant_0.5" if winner_name == "tie" else winner_name
    control = "adaptive" if selected == "adaptive" else "best_constant"
    assert report["selection"] == {
        "selected": selected, "selected_control": control, "before_dev": True,
        "best_constant": "constant_0.5" if winner_name == "tie" else "constant_0.25"}
    assert scored == ["constant_0.5", "constant_0.25", "constant_0.75", "constant_0.05", "constant_0.95", "adaptive"]
    assert [options for options, _ in fits] == [{}, {"shuffle_seed": 1}]
    assert fits[0][1] == report["gates"]["adaptive"]
    assert fits[1][1] == report["gates"]["shuffled_features"]
    assert len(observations) == 6 and all(docs is dev_docs for docs, _, _ in observations[2:])
    for _, options, _ in observations:
        assert options["context_policy"] == "uniform" and options["detailed"] is False
        assert options["lambda_val"] == 0. and options["use_depletion_bonus"] is False
        assert not options.get("gold_replay", False) and not options.get("use_oracle_concept", False)
    assert set(report["runs"]) == {"fixed_half", "best_constant", "adaptive", "shuffled_features"}
    assert set(report["autonomous"]) == {"fixed_half", control}
    assert autonomous == [report["gates"]["fixed_half"], report["gates"][control]]
    for run in report["autonomous"].values():
        assert run["generation"]["budget"] == 128
        assert run["rows"]
        for row in run["rows"]:
            assert row["gold"] is row["gold_upos"] is None
            assert row["context"]["gold_base_mass"] is row["context"]["gold_context_mass"] is None
            assert "terminal" not in row and "closure" not in row
    assert report["protocol"]["split_document_counts"] == {"bank": 2, "fit": 1, "calibration": 1, "dev": 1}
    assert not any(report["protocol"]["exact_surface_document_overlaps"].values())
    assert not report["protocol"]["test_evaluated"] and not report["protocol"]["primary_SNN_changed"]
    assert model.fingerprint() == before and model.memory.fingerprint() == bank_before


def test_context_tuning_unsupported_calibration_aborts_before_confirmation(monkeypatch):
    from types import SimpleNamespace

    docs = [[[Token(name, name, "NOUN")]] for name in ("bank", "fit", "calibration", "dev")]
    model = SimpleNamespace(training_documents=docs[0])
    fit_rows = _context_tuning_rows(8)
    calibration_rows = deepcopy(fit_rows)
    for row in calibration_rows:
        row["context"]["gold_base_mass"] = row["context"]["gold_context_mass"] = 0.
    seen = []

    def fake_observe(owner, documents, mode, **options):
        assert owner is model
        assert documents is docs[1] or documents is docs[2]
        seen.append(documents)
        return {"rows": fit_rows if documents is docs[1] else calibration_rows}

    monkeypatch.setattr(diagnostic, "observe", fake_observe)
    monkeypatch.setattr(diagnostic, "ObservedDecoder", lambda *a, **k: pytest.fail("Generated without a valid selection"))
    with pytest.raises(ValueError, match="calibration has no supported targets"):
        diagnostic.run_context_tuning_probe(model, *docs[1:])
    assert len(seen) == 2 and seen[0] is docs[1] and seen[1] is docs[2]


@pytest.mark.parametrize("offset,count,message", [
    (-1, 1, "requires dev-offset=208"), (0, 16, "requires dev-offset=208"),
    (144, 64, "requires dev-offset=208"), (207, 1, "requires dev-offset=208"),
    (209, 1, "requires dev-offset=208"), (208, -1, "Require 1 <= dev-count <= 64"),
    (208, 0, "Require 1 <= dev-count <= 64"), (208, 65, "Require 1 <= dev-count <= 64"),
])
def test_context_tuning_cli_invalid_slice_fails_before_IO(monkeypatch, capsys, offset, count, message):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid context-tuning arguments reached resource checks or IO")

    for name in ("in_capped_job", "digest", "load_cached_corpus", "run_context_tuning_probe"):
        monkeypatch.setattr(diagnostic, name, forbidden)
    monkeypatch.setattr(FrontierModel, "load", forbidden)
    with pytest.raises(SystemExit) as error:
        diagnostic.main(["--checkpoint", "unused.npz", "--output", "unused.json",
                         "--experiment", "v2.0.7-context-tuning", "--dev-offset", str(offset), "--dev-count", str(count)])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("count", [1, 64])
def test_context_tuning_cli_valid_boundary_counts_still_require_limited_run(monkeypatch, capsys, count):
    checks = []

    def forbidden(*args, **kwargs):
        pytest.fail("Uncapped context tuning reached IO")

    monkeypatch.setattr(diagnostic, "in_capped_job", lambda: checks.append(True) or False)
    for name in ("digest", "load_cached_corpus", "run_context_tuning_probe"):
        monkeypatch.setattr(diagnostic, name, forbidden)
    monkeypatch.setattr(FrontierModel, "load", forbidden)
    with pytest.raises(SystemExit) as error:
        diagnostic.main(["--checkpoint", "unused.npz", "--output", "unused.json",
                         "--experiment", "v2.0.7-context-tuning", "--dev-offset", "208", "--dev-count", str(count)])
    assert error.value.code == 2 and checks == [True]
    assert "Run under tools/limited_run.py" in capsys.readouterr().err


@pytest.mark.parametrize("bank_count,count", [(127, 1), (129, 64), (128, 1), (128, 64)])
def test_context_tuning_cli_requires_train128_and_dispatches_exact_reserved_slices(
        model, monkeypatch, capsys, bank_count, count):
    train = [[Token(f"train-{i}", f"train-{i}", "NOUN")] for i in range(256)]
    dev = [[Token(f"dev-{i}", f"dev-{i}", "NOUN")] for i in range(272)]
    monkeypatch.setattr(model, "training_documents", train[:bank_count])
    monkeypatch.setattr(model, "fingerprint", lambda: "frozen-model")
    monkeypatch.setattr(Config, "report", lambda self: {"parameters": asdict(self)})
    monkeypatch.setattr(diagnostic, "in_capped_job", lambda: True)
    monkeypatch.setattr(FrontierModel, "load", lambda *args, **kwargs: model)
    monkeypatch.setattr(diagnostic, "digest", lambda *args: "frozen-hash")
    corpus_calls = []

    class Dispatched(Exception):
        pass

    def corpus(**options):
        assert bank_count == 128  # Other pilots must fail before corpus IO.
        corpus_calls.append(options)
        return {"train": train, "dev": dev[:208 + count], "test": object()}, {
            "selected": {"dev": list(range(208 + count))}, "cache_sha256": "frozen-hash"}

    def dispatch(owner, fit_documents, calibration_documents, documents):
        assert owner is model
        assert fit_documents == train[128:192]
        assert calibration_documents == train[192:256]
        assert documents == dev[208:208 + count]
        assert len(fit_documents) == len(calibration_documents) == 64
        assert len(owner.training_documents) == 128
        raise Dispatched

    monkeypatch.setattr(diagnostic, "load_cached_corpus", corpus)
    monkeypatch.setattr(diagnostic, "run_context_tuning_probe", dispatch)
    # Fake only filesystem queries, and stop at dispatch: no artifact is created.
    with monkeypatch.context() as paths:
        paths.setattr(diagnostic.Path, "is_dir", lambda *a: True)
        paths.setattr(diagnostic.Path, "exists", lambda *a: False)
        paths.setattr(diagnostic.Path, "is_file", lambda *a: False)
        paths.setattr(diagnostic.Path, "rglob", lambda *a: iter(()))
        paths.setattr(diagnostic.Path, "glob", lambda *a: iter(()))
        paths.setattr(diagnostic.Path, "open", lambda *a, **k: pytest.fail("CLI test attempted file IO"))
        with pytest.raises(Dispatched if bank_count == 128 else SystemExit) as error:
            diagnostic.main(["--checkpoint", "unused.npz", "--output", "D:/unused/context-gate.json",
                             "--experiment", "v2.0.7-context-tuning", "--dev-offset", "208", "--dev-count", str(count)])
    if bank_count == 128:
        assert corpus_calls == [{"train_count": 256, "dev_count": 208 + count, "test_count": 1}]
    else:
        assert error.value.code == 2 and not corpus_calls
        assert "requires the frozen train128 pilot" in capsys.readouterr().err


def _v208_rows(count=60):
    rows = []
    for i in range(count):
        label = i % 3
        rows.append({"gold": ("alpha", "beta", "EOS")[label], "gold_in_train_vocabulary": True,
                     "word_readout": {"features": [float(label == 0), float(label == 1),
                                                    7., 7. + label * 1e-10],
                                      "gold_retrieval_mass": 0.}})
    return rows


def _v208_bank_readout(bank, kind="linear"):
    words = list(bank.vocabulary[0])
    head = {"kind": kind, "words": words, "bias": np.log(np.full(len(words), 1. / len(words))).tolist()}
    if kind == "linear":
        width = bank.config.d_hidden + bank.config.d_z
        head.update(features="h_then_key", mean=[0.] * width, scale=[1.] * width,
                    weights=np.zeros((width, len(words))).tolist())
    return head


def test_v208_api_defaults_guard_legacy_and_full_batch_budget():
    from inspect import signature

    for function in (ObservedDecoder, observe):
        parameters = signature(function).parameters
        for name, default in (("state_policy", "legacy"), ("capture_readout", False),
                              ("word_readout", None), ("readout_weight", 0.)):
            assert parameters[name].default == default
    parameters = signature(diagnostic.fit_word_readout).parameters
    for name, default in (("kind", "linear"), ("epochs", 120), ("l2", .01), ("shuffle_seed", None)):
        assert parameters[name].default == default


@pytest.mark.parametrize("mode", ["teacher_forcing", "autonomous"])
def test_v208_legacy_defaults_and_capture_are_bit_identical(model, monkeypatch, mode):
    def forbidden(*args, **kwargs):
        pytest.fail("Legacy observation must not construct or evaluate a word readout")

    monkeypatch.setattr(diagnostic.WordReadoutMemory, "__init__", forbidden)
    monkeypatch.setattr(diagnostic, "word_readout_log_probabilities", forbidden)
    monkeypatch.setattr(diagnostic.ConsumedWordState, "__init__", forbidden)
    before = model.fingerprint()
    options = dict(detailed=False, max_steps=4, oracle_boundary=False, capture_dynamics=True)
    baseline = observe(model, model.training_documents, mode, **options)
    explicit = observe(model, model.training_documents, mode, state_policy="legacy", capture_readout=False,
                       word_readout=None, readout_weight=0., **options)
    captured = observe(model, model.training_documents, mode, capture_readout=True, **options)
    assert explicit == baseline
    assert all("word_readout" not in row for row in baseline["rows"])
    for row in captured["rows"]:
        readout = row.pop("word_readout")
        assert readout["features"] == row["dynamics"]["h"] + row["dynamics"]["key"]
        assert len(readout["features"]) == 384
        assert readout["gold_retrieval_mass"] == row["gold_mixed_mass"]
    assert captured == baseline
    assert model.fingerprint() == before


def test_v208_consumed_state_canonicalizes_all_metadata_and_ignores_votes(model):
    before = model.fingerprint()
    actual = diagnostic.ConsumedWordState(model)
    expected = State(model.vectors, model.automaton, model.config)
    assert isinstance(actual, ObservedState)
    assert actual.vectors is expected.vectors is model.vectors
    assert actual.automaton is expected.automaton is model.automaton
    assert actual.config is model.config
    tokens = [*model.training_documents[0], Token("NovelWord", "dog", "NOUN"),
              model.training_documents[1][0]]
    for token in tokens:
        poisoned = replace(token, lemma="never", upos="ADV", xpos="WDT", role="OBJ", head=99, deprel="neg")
        canonical = model.vocabulary.tokens.get(token.text, Token(token.text, token.text.lower(), "X"))
        wanted = expected.advance(canonical)
        update = actual.advance(poisoned, predicted_role="not-a-role", predicted_concept=-100)
        assert update == wanted
        assert state_payload(actual) == state_payload(expected)
        assert actual._token == canonical
        measurement = actual.measurements[-1]
        assert measurement["concept"] == measurement["lexical_concept"] == model.vocabulary.concept(canonical)
        assert measurement["event_role"] == update["automaton_role"]
        assert measurement["input_metadata"]["lexical_source"] == (
            "bank_lexicon" if token.text in model.vocabulary.tokens else "surface_only_OOV")
    assert len(actual.measurements) == len(tokens)
    assert model.fingerprint() == before


def test_v208_consumed_event_role_is_predicted_after_pending_reset(model, monkeypatch):
    state = diagnostic.ConsumedWordState(model)
    state.r, state.boundary_pending = "BOUNDARY", True
    state.h[0] = 1.
    calls = []
    predict = model.automaton.predict

    def record(context, token):
        calls.append((context.r, context.boundary_pending, token))
        return predict(context, token)

    monkeypatch.setattr(model.automaton, "predict", record)
    token = model.training_documents[0][0]
    update = state.advance(replace(token, upos="VERB", lemma="invented"),
                           predicted_role="EOS", predicted_concept=NONE)
    assert calls == [("START", False, model.vocabulary.tokens[token.text])]
    assert update["event_role"] == update["automaton_role"]
    assert state.counters["boundary_reset"] == 1
    assert state.measurements[-1]["concept"] == model.vocabulary.concept(model.vocabulary.tokens[token.text])


def test_v208_consumed_eos_delegates_canonical_token_without_measurement(model, monkeypatch):
    state, expected = diagnostic.ConsumedWordState(model), ObservedState(model)
    token = model.vocabulary.tokens["Dogs"]
    state.advance(token)
    expected.advance(token)
    advance = ObservedState.advance
    seen = []

    def record(context, consumed, **kwargs):
        seen.append(consumed)
        return advance(context, consumed, **kwargs)

    monkeypatch.setattr(ObservedState, "advance", record)
    update = state.advance(Token("EOS", "poison", "VERB", "root", 99, "OBJ", "VBD"),
                           predicted_role="OBJ", predicted_concept=0)
    assert seen == [diagnostic.EOS_TOKEN] and seen[0] is diagnostic.EOS_TOKEN
    assert update == advance(expected, diagnostic.EOS_TOKEN)
    assert state_payload(state) == state_payload(expected)
    assert len(state.measurements) == 1
    assert state.counters["eos_reset"] == 1


def test_v208_observed_state_still_honors_legacy_selected_metadata(model):
    token = model.training_documents[0][0]
    observed = ObservedState(model)
    expected = State(model.vectors, model.automaton, model.config)
    options = dict(predicted_role="OBJ", predicted_concept=NONE)
    assert observed.advance(token, **options) == expected.advance(token, **options)
    assert state_payload(observed) == state_payload(expected)
    assert observed.measurements[-1]["event_role"] == "OBJ"
    assert observed.measurements[-1]["concept"] == NONE
    assert "input_metadata" not in observed.measurements[-1]
    assert not np.any(observed.B)
    consumed = diagnostic.ConsumedWordState(model)
    consumed.advance(token, **options)
    assert consumed.measurements[-1]["concept"] != NONE
    assert causal_state_digest(consumed) != causal_state_digest(observed)


@pytest.mark.parametrize("options", [
    {"metadata_policy": "joint"}, {"metadata_policy": "shadow"}, {"state_noise": .01},
    {"pointer_bonus": 0.}, {"pointer_bonus": 1.},
])
def test_v208_consumed_policy_rejects_incompatible_decoder_controls(model, monkeypatch, options):
    monkeypatch.setattr(model.memory, "retrieve", lambda *a, **k: pytest.fail("Validation must precede retrieval"))
    with pytest.raises(ValueError):
        ObservedDecoder(model, [], detailed=False, state_policy="consumed_word", **options)
    with pytest.raises(ValueError):
        observe(model, model.training_documents, "teacher_forcing", detailed=False,
                state_policy="consumed_word", **options)


def test_v208_consumed_policy_rejects_oracles_noise_and_wrong_state(model, monkeypatch):
    monkeypatch.setattr(model.memory, "retrieve", lambda *a, **k: pytest.fail("Validation must precede retrieval"))
    for options in ({"gold_replay": True}, {"use_oracle_concept": True}):
        with pytest.raises(ValueError):
            observe(model, model.training_documents, "teacher_forcing", state_policy="consumed_word", **options)
    decoder = ObservedDecoder(model, [], detailed=False, state_policy="consumed_word")
    for options in ({"oracle_concept": True}, {"p_noise": .1}, {"state": ObservedState(model)}):
        with pytest.raises(ValueError):
            decoder.run([], **options)
    for policy in (None, "consumed", "LEGACY", True):
        with pytest.raises(ValueError):
            ObservedDecoder(model, [], state_policy=policy)
        with pytest.raises(ValueError):
            observe(model, model.training_documents, "teacher_forcing", state_policy=policy)


def test_v208_capture_is_preselection_h_then_key_and_gold_masses_are_targets_only(model):
    before = model.fingerprint()
    head = _v208_bank_readout(model.memory, "frequency")
    document = model.training_documents[0][:1]
    decoder = ObservedDecoder(model, document, detailed=False, context_policy="uniform",
                              state_policy="consumed_word", capture_readout=True, word_readout=head,
                              readout_weight=.4, lambda_val=0., use_depletion_bonus=False)
    state = diagnostic.ConsumedWordState(model)
    previous = None
    for position in range(3):
        features = np.concatenate((state.h, state.key())).copy()
        payload = deepcopy(state_payload(state))
        _, _, info = decoder.step(state, previous)
        row = decoder.rows[-1]
        capture = row["word_readout"]
        np.testing.assert_array_equal(capture["features"], features)
        assert len(features) == 384
        assert state_payload(state) == payload
        assert row["causal_state_sha256"] == causal_state_digest(state)
        if position < 2:
            gold = document[0].text if position == 0 else "EOS"
            assert capture["gold_retrieval_mass"] == decoder.memory.retrieval_probabilities.get(gold, 0.)
            assert capture["gold_readout_mass"] == pytest.approx(1. / len(head["words"]))
        else:
            assert row["gold"] is None
            assert capture["gold_retrieval_mass"] is capture["gold_readout_mass"] is None
        previous = info["retrieval"].node
        token = model.training_documents[0][position]
        state.advance(token, boundary=token.text in diagnostic.HARD)
        state.last_word = token.text
    assert model.fingerprint() == before


def test_v208_collect_is_complete_sanitized_teacher_replay_with_fixed_controls(model, monkeypatch):
    before = model.fingerprint()
    documents = [model.training_documents[0] + [Token("NovelWord", "sing", "VERB")], []]
    init = ObservedDecoder.__init__
    decoders = []

    def capture_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        decoders.append(self)

    monkeypatch.setattr(ObservedDecoder, "__init__", capture_init)
    rows = diagnostic.collect_word_readout_rows(model, documents)
    assert len(rows) == sum(len(doc) + 1 for doc in documents)
    for doc_id, document in enumerate(documents):
        decoder = decoders[doc_id]
        assert decoder.config.lambda_m == decoder.config.beta_a == 0.
        assert decoder.memory.policy == "uniform" and decoder.memory.gate is None
        assert decoder.force_exact and decoder.capture_readout and not decoder.detailed
        assert decoder.state_policy == "consumed_word"
        state = State(model.vectors, model.automaton, model.config)
        selected = [row for row in rows if row["document"] == doc_id]
        assert [row["position"] for row in selected] == list(range(len(document) + 1))
        assert [row["gold"] for row in selected] == [t.text for t in document] + ["EOS"]
        for row, token in zip(selected, [*document, diagnostic.EOS_TOKEN]):
            np.testing.assert_array_equal(row["word_readout"]["features"], np.concatenate((state.h, state.key())))
            assert row["causal_state_sha256"] == causal_state_digest(state)
            context = row["context"]
            assert context["weight"] == (.5 if context["candidate_count"] else 0.)
            if token.text != "EOS":
                lexical = model.vocabulary.tokens.get(token.text, Token(token.text, token.text.lower(), "X"))
                state.advance(lexical, boundary=token.text in diagnostic.HARD)
                state.last_word = token.text
    assert model.fingerprint() == before


def test_v208_collect_poisoned_annotations_and_prefix_extension_cannot_change_features(model):
    dogs, sing, punctuation = model.training_documents[0]
    document = [dogs, sing, punctuation, Token("NovelWord", "dog", "NOUN")]
    poisoned = [replace(t, lemma="never", upos="ADV", xpos="WDT", role="MOD", head=77, deprel="neg")
                for t in document]
    before = model.fingerprint()
    baseline = diagnostic.collect_word_readout_rows(model, [document])
    altered = diagnostic.collect_word_readout_rows(model, [poisoned])
    for left, right in zip(baseline, altered):
        for name in ("word_readout", "causal_state_sha256", "prediction", "top3", "context"):
            assert left[name] == right[name], name
    for prefix_length in (0, 1, 2):
        prefix = diagnostic.collect_word_readout_rows(model, [document[:prefix_length]])
        assert prefix[-1]["gold"] == "EOS" and baseline[prefix_length]["gold"] != "EOS"
        for left, right in zip(prefix, baseline):
            for name in ("causal_state_sha256", "prediction", "top3"):
                assert left[name] == right[name], name
            assert left["word_readout"]["features"] == right["word_readout"]["features"]
    unrelated = diagnostic.collect_word_readout_rows(model, [[Token("OtherFuture", "other", "ADJ")]])
    assert unrelated[0]["word_readout"]["features"] == baseline[0]["word_readout"]["features"]
    assert unrelated[0]["prediction"] == baseline[0]["prediction"]
    assert model.fingerprint() == before


def test_v208_collect_continues_after_real_no_candidates_without_consuming_predictions(model, monkeypatch):
    documents = model.training_documents
    before = model.fingerprint()
    expected = diagnostic.collect_word_readout_rows(model, documents)
    monkeypatch.setattr(ObservedDecoder, "scores", lambda *a, **k: ({}, {"empty_support": 1}))
    stopped = observe(model, documents, "teacher_forcing", detailed=False, context_policy="uniform",
                      state_policy="consumed_word", capture_readout=True)
    assert all(doc["termination"] == "no_candidates" for doc in stopped["documents"])
    assert len(stopped["rows"]) == len(documents)
    rows = diagnostic.collect_word_readout_rows(model, documents)
    assert len(rows) == sum(len(doc) + 1 for doc in documents)
    assert all(row["prediction"] is None for row in rows)
    for row, original in zip(rows, expected):
        for name in ("document", "position", "gold", "causal_state_sha256", "context"):
            assert row[name] == original[name], name
        assert row["word_readout"]["features"] == original["word_readout"]["features"]
        assert row["word_readout"]["gold_retrieval_mass"] == original["word_readout"]["gold_retrieval_mass"]
    assert model.fingerprint() == before


@pytest.mark.parametrize("epochs,l2", [(0, .07), (1, .07), (6, .07), (6, 20.)])
def test_v208_linear_fit_matches_initial_prior_fullbatch_objective_and_armijo_steps(epochs, l2):
    rows, words = _v208_rows(10), ["beta", "EOS", "alpha", "unused"]
    before = deepcopy(rows)
    head = diagnostic.fit_word_readout(rows, words, epochs=epochs, l2=l2)
    raw = np.asarray([row["word_readout"]["features"] for row in rows])
    mean, scale = raw.mean(axis=0), raw.std(axis=0)
    scale[scale < 1e-8] = 1.
    design = (raw - mean) / scale / math.sqrt(raw.shape[1])
    targets = np.asarray([words.index(row["gold"]) for row in rows])
    counts = np.bincount(targets, minlength=len(words))
    weights = np.zeros((raw.shape[1], len(words)))
    bias = np.log((counts + .5) / (len(rows) + .5 * len(words)))

    def objective(w, b):
        logits = design @ w + b
        logp = logits - np.logaddexp.reduce(logits, axis=1)[:, None]
        residual = (np.exp(logp) - np.eye(len(words))[targets]) / len(rows)
        loss = -logp[np.arange(len(rows)), targets].mean() + .5 * l2 * np.square(w).sum()
        return loss, design.T @ residual + l2 * w, residual.sum(axis=0)

    loss, dw, db = objective(weights, bias)
    losses, steps = [loss], []
    for _ in range(epochs):
        squared = np.square(dw).sum() + db @ db
        if squared <= 1e-18:
            break
        step = 1.
        for _ in range(30):
            candidate = objective(weights - step * dw, bias - step * db)
            if candidate[0] <= loss - 1e-4 * step * squared:
                break
            step *= .5
        else:
            pytest.fail("Independent Armijo reference did not find a step")
        weights, bias = weights - step * dw, bias - step * db
        loss, dw, db = candidate
        losses.append(loss)
        steps.append(step)
    assert head["words"] == words and head["target_counts"] == counts.tolist()
    assert head["fit_rows"] == 10 and head["oov_fit_rows"] == 0
    assert head["prior_pseudocount"] == .5 and head["shuffle_seed"] is None
    assert head["features"] == "h_then_key"
    assert head["epochs_budget"] == epochs and head["epochs_completed"] == len(losses) - 1
    assert head["parameter_count"] == weights.size + bias.size and head["l2"] == l2
    np.testing.assert_array_equal(head["mean"], mean)
    np.testing.assert_array_equal(head["scale"], scale)
    assert head["scale"][2:] == [1., 1.]
    np.testing.assert_allclose(head["weights"], weights, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(head["bias"], bias, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(head["losses"], losses, atol=1e-12, rtol=1e-12)
    assert all(b <= a for a, b in zip(head["losses"], head["losses"][1:]))
    logp = diagnostic.word_readout_log_probabilities(raw, head)
    expected_loss = -logp[np.arange(len(rows)), targets].mean() + .5 * l2 * np.square(head["weights"]).sum()
    assert head["losses"][-1] == pytest.approx(expected_loss)
    if epochs == 0:
        assert not np.any(head["weights"])
    if epochs == 1:
        assert steps == [1.]
    if l2 == 20.:
        assert any(step < 1. for step in steps)
    assert json.loads(json.dumps(head, allow_nan=False)) == head
    assert rows == before


def test_v208_frequency_is_smoothed_bias_only_in_exact_word_order_without_oov_relabeling():
    words = ["beta", "UNK", "EOS", "alpha"]
    rows = [{"gold": gold} for gold in ("alpha", "alpha", "beta", "EOS", "missing", None)]
    head = diagnostic.fit_word_readout(rows, words, kind="frequency", epochs=0)
    probabilities = np.array([1.5, .5, 1.5, 2.5]) / 6.
    assert head["words"] == words and head["target_counts"] == [1, 0, 1, 2]
    assert head["fit_rows"] == 4 and head["oov_fit_rows"] == 1
    assert head["parameter_count"] == 4 and head["prior_pseudocount"] == .5
    np.testing.assert_allclose(head["bias"], np.log(probabilities), atol=1e-15)
    features = np.array([[0., 1.], [1e100, -1e100]])
    result = diagnostic.word_readout_log_probabilities(features, head)
    np.testing.assert_allclose(result, np.tile(np.log(probabilities), (2, 1)), atol=1e-14)
    np.testing.assert_array_equal(result[0], diagnostic.word_readout_log_probabilities(features[0], head))
    assert json.loads(json.dumps(head, allow_nan=False)) == head


def test_v208_fit_scaler_uses_only_iv_training_and_evaluation_cannot_refit():
    rows, words = _v208_rows(12), ["beta", "UNK", "EOS", "alpha"]
    excluded = [{"gold": None}, {"gold": "missing", "gold_in_train_vocabulary": False,
                                "word_readout": {"features": [1e90] * 4}}]
    baseline = diagnostic.fit_word_readout(rows, words, epochs=3)
    actual = diagnostic.fit_word_readout(rows + excluded, words, epochs=3)
    assert actual.pop("oov_fit_rows") == 1
    assert actual == {k: v for k, v in baseline.items() if k != "oov_fit_rows"}
    assert baseline["target_counts"][words.index("UNK")] == 0
    assert baseline["fit_rows"] == len(rows)
    frozen = deepcopy(baseline)
    evaluation = deepcopy(rows)
    for row in evaluation:
        row["word_readout"]["features"] = [100.] * 4
    diagnostic.word_readout_likelihood(evaluation, baseline, weight=.5)
    diagnostic.word_readout_log_probabilities([r["word_readout"]["features"] for r in evaluation], baseline)
    assert baseline == frozen


def test_v208_shuffled_targets_reproduce_permutation_and_fail_learnable_phantom():
    rows, words = _v208_rows(), ["beta", "EOS", "alpha"]
    before = deepcopy(rows)
    aligned = diagnostic.fit_word_readout(rows, words, epochs=40)
    shuffled = diagnostic.fit_word_readout(rows, words, epochs=40, shuffle_seed=17)
    assert aligned == diagnostic.fit_word_readout(rows, words, epochs=40)
    assert shuffled == diagnostic.fit_word_readout(rows, words, epochs=40, shuffle_seed=17)
    permutation = np.random.default_rng(17).permutation(len(rows))
    permuted = [dict(row, gold=rows[int(index)]["gold"]) for row, index in zip(rows, permutation)]
    explicit = diagnostic.fit_word_readout(permuted, words, epochs=40)
    assert {k: v for k, v in shuffled.items() if k != "shuffle_seed"} == {
        k: v for k, v in explicit.items() if k != "shuffle_seed"}
    assert shuffled["target_counts"] == aligned["target_counts"] == [20, 20, 20]
    assert shuffled["mean"] == aligned["mean"] and shuffled["scale"] == aligned["scale"]
    frequency = diagnostic.fit_word_readout(rows, words, kind="frequency", epochs=0)
    losses = [diagnostic.word_readout_likelihood(rows, head, weight=1.)["all"]["in_vocabulary_nll"]
              for head in (aligned, shuffled, frequency)]
    assert losses[0] < losses[1] - .2 and losses[0] < losses[2] - .2
    assert rows == before


@pytest.mark.parametrize("kind", ["linear", "frequency"])
@pytest.mark.parametrize("rows", [[], [{"gold": None}], [{"gold": "missing"}]])
def test_v208_fit_rejects_no_iv_labelled_rows(kind, rows):
    with pytest.raises(ValueError, match="in-vocabulary"):
        diagnostic.fit_word_readout(rows, ["alpha", "EOS"], kind=kind, epochs=0)


@pytest.mark.parametrize("options", [
    {"kind": "unknown"}, {"epochs": -1}, {"epochs": True}, {"epochs": 1.5},
    {"l2": -.1}, {"l2": float("nan")}, {"l2": float("inf")},
])
def test_v208_fit_rejects_invalid_hyperparameters(options):
    with pytest.raises(ValueError):
        diagnostic.fit_word_readout(_v208_rows(3), ["alpha", "beta", "EOS"], **options)


def test_v208_fit_rejects_duplicate_words_and_nonfinite_or_ragged_features():
    for words in ([], ["alpha", "alpha"]):
        with pytest.raises(ValueError):
            diagnostic.fit_word_readout(_v208_rows(3), words, epochs=0)
    for features in ([float("nan")] * 4, [float("inf")] * 4, [], [1., 2.]):
        rows = _v208_rows(3)
        rows[0]["word_readout"]["features"] = features
        with pytest.raises(ValueError):
            diagnostic.fit_word_readout(rows, ["alpha", "beta", "EOS"], epochs=0)


@pytest.mark.parametrize("kind", ["linear", "frequency"])
def test_v208_logsoftmax_matches_scalar_batch_and_stays_finite_for_extreme_logits(kind):
    head = {"kind": kind, "bias": [10000., -10000., 2.], "mean": [2., -1.], "scale": [2., 4.],
            "weights": [[2., -3., .1], [-1., 2., -.5]]}
    features = np.array([[10000., -10000.], [-10000., 10000.], [2., -1.]])
    before = deepcopy(head)
    values = (features - head["mean"]) / head["scale"]
    logits = (values @ np.asarray(head["weights"]) / math.sqrt(2) + head["bias"] if kind == "linear"
              else np.tile(head["bias"], (3, 1)))
    expected = logits - np.logaddexp.reduce(logits, axis=1)[:, None]
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        batch = diagnostic.word_readout_log_probabilities(features, head)
        single = diagnostic.word_readout_log_probabilities(features[0], head)
    assert batch.shape == (3, 3) and single.shape == (3,)
    assert np.isfinite(batch).all() and batch.min() < -1000
    np.testing.assert_allclose(batch, expected, atol=1e-10, rtol=1e-12)
    np.testing.assert_allclose(single, batch[0], atol=1e-12)
    np.testing.assert_allclose(np.exp(batch).sum(axis=1), 1., atol=1e-14)
    assert head == before


@pytest.mark.parametrize("history", [[], ["cue"]])
@pytest.mark.parametrize("query_row", [0, 1])
def test_v208_memory_zero_weight_is_exact_base_identity_and_bypasses_features(
        pointer_bank, monkeypatch, history, query_row):
    before = pointer_bank.fingerprint()
    key, previous = pointer_bank.keys[query_row], int(pointer_bank.S.record_nodes[0])
    context = ContextMemory(pointer_bank, "uniform")
    context.history = history
    base = context.retrieve(key, previous_node=previous)
    calls = []

    def retrieve(self, query, previous_node=None, use_semantic=None, force_exact=True):
        np.testing.assert_array_equal(query, key)
        calls.append((previous_node, use_semantic, force_exact))
        return base

    monkeypatch.setattr(ContextMemory, "retrieve", retrieve)
    monkeypatch.setattr(diagnostic, "word_readout_log_probabilities",
                        lambda *a, **k: pytest.fail("Weight zero must bypass feature evaluation"))
    memory = diagnostic.WordReadoutMemory(pointer_bank, _v208_bank_readout(pointer_bank), 0., context.contexts)
    assert isinstance(memory, ContextMemory) and memory.contexts is context.contexts
    memory.history = history
    actual = memory.retrieve(key, previous_node=previous, use_semantic=True)
    assert actual is base and memory.retrieval_probabilities is base.probabilities[0]
    assert memory.word_probabilities == {} and calls == [(previous, True, True)]
    assert pointer_bank.fingerprint() == before


@pytest.mark.parametrize("kind", ["linear", "frequency"])
@pytest.mark.parametrize("weight", [.25, 1.])
def test_v208_memory_mixes_full_bank_support_only_and_preserves_auxiliary_identity(
        pointer_bank, monkeypatch, kind, weight):
    before = pointer_bank.fingerprint()
    previous = int(pointer_bank.S.record_nodes[0])
    key = pointer_bank.keys[1]
    context = ContextMemory(pointer_bank, "uniform")
    context.history = ["cue"]
    original = context.retrieve(key, previous_node=previous)
    assert original.route == "pointer"
    sparse = ({"cue": .7, "next": .3}, *original.probabilities[1:])
    base = replace(original, probabilities=sparse, prediction=tuple(max(p, key=p.get) for p in sparse))
    monkeypatch.setattr(ContextMemory, "retrieve", lambda *a, **k: base)
    head = _v208_bank_readout(pointer_bank, kind)
    head["bias"] = np.linspace(-1., 1., len(head["words"])).tolist()
    if kind == "linear":
        head["weights"][0] = np.linspace(-.4, .4, len(head["words"])).tolist()
    frozen = deepcopy(head)
    memory = diagnostic.WordReadoutMemory(pointer_bank, head, weight, context.contexts)
    memory.features = np.linspace(-1., 1., pointer_bank.config.d_hidden + pointer_bank.config.d_z)
    result = memory.retrieve(key, previous_node=previous)
    probabilities = np.exp(diagnostic.word_readout_log_probabilities(memory.features, head))
    expected = {word: (1 - weight) * sparse[0].get(word, 0.) + weight * p
                for word, p in zip(head["words"], probabilities)}
    assert set(result.probabilities[0]) == set(pointer_bank.vocabulary[0])
    assert set(result.probabilities[0]) <= set(result.tokens)
    assert all(p > 0 for p in result.probabilities[0].values())
    assert result.probabilities[0] == pytest.approx(expected)
    assert math.fsum(result.probabilities[0].values()) == pytest.approx(1.)
    assert list(result.probabilities[0]) == sorted(expected, key=lambda w: (-expected[w], pointer_bank._field_ranks[0][w]))
    assert result.prediction == tuple(max(p, key=p.get) for p in result.probabilities)
    assert result.prediction[1:] == base.prediction[1:]
    for actual, original_field in zip(result.probabilities[1:], base.probabilities[1:]):
        assert actual is original_field
    for field in fields(base):
        if field.name not in {"probabilities", "prediction"}:
            assert getattr(result, field.name) is getattr(base, field.name), field.name
    assert memory.retrieval_probabilities is sparse[0]
    assert head == frozen and pointer_bank.fingerprint() == before
    for name in ("bias", "mean", "scale", "weights"):
        if name in memory.readout:
            assert not memory.readout[name].flags.writeable


@pytest.mark.parametrize("weight", [True, False, "0.5", None, -.1, 1.1, float("nan"), float("inf")])
def test_v208_memory_rejects_invalid_mixture_weights(pointer_bank, weight):
    with pytest.raises(ValueError):
        diagnostic.WordReadoutMemory(pointer_bank, _v208_bank_readout(pointer_bank), weight)


def test_v208_memory_rejects_wrong_vocabulary_schema_and_h_plus_key_dimensions(pointer_bank):
    valid = _v208_bank_readout(pointer_bank)
    malformed = [None, [], {}, {**valid, "kind": "unknown"}, {**valid, "features": "key_then_h"},
                 {**valid, "words": list(reversed(valid["words"]))},
                 {**valid, "words": valid["words"] + ["fake-token"]},
                 {**valid, "words": valid["words"][:-1]}]
    for field in ("bias", "mean", "scale", "weights"):
        malformed.append({**valid, field: valid[field][:-1]})
        malformed.append({k: v for k, v in valid.items() if k != field})
    malformed.extend([{**valid, "weights": np.asarray(valid["weights"]).T.tolist()},
                      {**valid, "scale": [0.] * len(valid["scale"])},
                      {**valid, "scale": [-1.] * len(valid["scale"])}])
    for head in malformed:
        with pytest.raises(ValueError):
            diagnostic.WordReadoutMemory(pointer_bank, head, 0.)


@pytest.mark.parametrize("field", ["bias", "mean", "scale", "weights"])
@pytest.mark.parametrize("bad", ["0.5", True, float("nan"), float("inf")])
def test_v208_memory_rejects_non_numeric_or_boolean_elements_even_in_mixed_arrays(pointer_bank, field, bad):
    head = _v208_bank_readout(pointer_bank)
    values = np.asarray(head[field], dtype=object)
    values.flat[0] = bad
    head[field] = values.tolist()
    with pytest.raises(ValueError):
        diagnostic.WordReadoutMemory(pointer_bank, head, .5)


def test_v208_decoder_rejects_incompatible_word_readout_controls(model, monkeypatch):
    monkeypatch.setattr(model.memory, "retrieve", lambda *a, **k: pytest.fail("Validation must precede retrieval"))
    options = dict(detailed=False, context_policy="uniform", word_readout=_v208_bank_readout(model.memory))
    for changed in ({"context_policy": None}, {"context_policy": "cosine"}, {"detailed": True},
                    {"scoring": "no_auto"}, {"metadata_policy": "joint"}, {"metadata_policy": "shadow"},
                    {"context_gate": {"kind": "constant", "alpha": .5}}):
        with pytest.raises(ValueError):
            ObservedDecoder(model, [], **{**options, **changed})
    with pytest.raises(ValueError):
        ObservedDecoder(model, [], detailed=False, readout_weight=.1)


@pytest.mark.parametrize("weight", [0., .25, 1.])
def test_v208_likelihood_keeps_iv_denominators_oov_and_infinite_full_nll(weight):
    head = {"kind": "frequency", "words": ["beta", "EOS", "alpha"], "bias": np.log([.3, .2, .5]).tolist()}
    rows = []
    for gold, iv, base in (("alpha", True, 1e-240), ("beta", True, 0.), ("EOS", True, .2), ("OOV", False, 0.)):
        rows.append({"gold": gold, "gold_in_train_vocabulary": iv, "prediction": "irrelevant",
                     "gold_mixed_mass": .99, "gold_E_mass": .99,
                     "word_readout": {"features": [0., 0.], "gold_retrieval_mass": base, "gold_readout_mass": .99}})
    rows.append({"gold": None})
    before = deepcopy(rows)
    result = diagnostic.word_readout_likelihood(rows, head, weight=weight)
    probabilities = [(1 - weight) * 1e-240 + weight * .5, weight * .3, .2, 0.]
    for group, ids in (("all", [0, 1, 2, 3]), ("non_EOS", [0, 1, 3]), ("EOS", [2])):
        report = result[group]
        supported = [i for i in ids if probabilities[i] > 0]
        iv = [i for i in ids if i != 3]
        unsupported_iv = [i for i in iv if probabilities[i] == 0]
        assert report["observed_targets"] == len(ids)
        assert report["in_vocabulary"] == len(iv) and report["out_of_vocabulary"] == len(ids) - len(iv)
        assert report["supported"] == len(supported) and report["zero_mass"] == len(ids) - len(supported)
        assert report["in_vocabulary_zero_mass"] == len(unsupported_iv)
        assert report["conditional_supported_nll"] == pytest.approx(
            -sum(math.log(probabilities[i]) for i in supported) / len(supported))
        assert report["in_vocabulary_nll_is_infinite"] == bool(unsupported_iv)
        if unsupported_iv:
            assert report["in_vocabulary_nll"] is None
        else:
            assert report["in_vocabulary_nll"] == pytest.approx(-sum(math.log(probabilities[i]) for i in iv) / len(iv))
        assert report["full_nll_is_infinite"] == (len(supported) != len(ids))
        if report["full_nll_is_infinite"]:
            assert report["full_nll"] is None
        else:
            assert report["full_nll"] == pytest.approx(-sum(math.log(probabilities[i]) for i in ids) / len(ids))
    if weight == 0.:
        assert result == diagnostic.word_readout_likelihood(rows)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert rows == before


@pytest.mark.parametrize("weight", [.25, 1.])
def test_v208_likelihood_counts_float64_underflow_as_zero_without_floor(weight):
    head = {"kind": "frequency", "words": ["alpha", "EOS"], "bias": [0., -2000.]}
    rows = [{"gold": "EOS", "gold_in_train_vocabulary": True,
             "word_readout": {"features": [0.], "gold_retrieval_mass": 0.}}]
    report = diagnostic.word_readout_likelihood(rows, head, weight=weight)
    assert report["all"]["in_vocabulary_nll"] is None
    assert report["all"]["in_vocabulary_zero_mass"] == 1
    assert report["all"]["full_nll"] is report["EOS"]["full_nll"] is None
    assert report["EOS"]["full_nll_is_infinite"]
    assert report["non_EOS"]["observed_targets"] == 0
    assert report["non_EOS"]["full_nll"] is None
    assert not report["non_EOS"]["full_nll_is_infinite"]


def test_v208_likelihood_zero_weight_bypasses_head_and_unlabelled_rows(monkeypatch):
    monkeypatch.setattr(diagnostic, "word_readout_log_probabilities",
                        lambda *a, **k: pytest.fail("Weight zero must not read a head or features"))
    rows = [{"gold": "alpha", "gold_in_train_vocabulary": True,
             "word_readout": {"gold_retrieval_mass": .25}}, {"gold": None}]
    expected = diagnostic.word_readout_likelihood(rows)
    assert diagnostic.word_readout_likelihood(rows, object(), weight=0.) == expected
    assert expected["all"]["full_nll"] == pytest.approx(-math.log(.25))
    empty = diagnostic.word_readout_likelihood([{"gold": None}])
    assert all(group["observed_targets"] == 0 and group["full_nll"] is None
               and not group["full_nll_is_infinite"] for group in empty.values())


def test_v208_real_observe_readouts_change_words_but_not_shared_teacher_states(model, monkeypatch):
    before = model.fingerprint()
    fit = diagnostic.fit_word_readout

    def small_fit(rows, words, **kwargs):
        return fit(rows, words, **{**kwargs, "epochs": 4})

    monkeypatch.setattr(diagnostic, "fit_word_readout", small_fit)
    rows = diagnostic.collect_word_readout_rows(model, model.training_documents)
    words = list(model.memory.vocabulary[0])
    linear = diagnostic.fit_word_readout(rows, words)
    options = dict(detailed=False, context_policy="uniform", state_policy="consumed_word", capture_readout=True,
                   capture_dynamics=True, lambda_val=0., use_depletion_bonus=False)
    base = observe(model, model.training_documents, "teacher_forcing", **options)
    alternative = next(word for word in ("Dogs", "Birds") if word != base["rows"][0]["prediction"])
    frequency = diagnostic.fit_word_readout([dict(row, gold=alternative) for row in rows] * 4,
                                           words, kind="frequency")
    frozen = deepcopy((linear, frequency))
    zero = observe(model, model.training_documents, "teacher_forcing", word_readout=linear, readout_weight=0., **options)
    zero_without_label = deepcopy(zero)
    zero_without_label["protocol"].pop("word_readout")
    assert zero_without_label == base
    learned = observe(model, model.training_documents, "teacher_forcing", word_readout=linear, readout_weight=.5, **options)
    biased = observe(model, model.training_documents, "teacher_forcing", word_readout=frequency, readout_weight=1., **options)
    assert biased["rows"][0]["prediction"] == alternative != base["rows"][0]["prediction"]
    for result in (base, zero, learned, biased):
        assert result["protocol"]["state_policy"] == "consumed_word"
        assert result["transitions"] == base["transitions"]
        assert len(result["rows"]) == len(rows)
        assert result["summary"]["full_prediction_accuracy"]["missing_predictions"] == 0
        for original, changed, collected in zip(base["rows"], result["rows"], rows):
            assert (original["document"], original["position"]) == (changed["document"], changed["position"])
            assert original["causal_state_sha256"] == changed["causal_state_sha256"] == collected["causal_state_sha256"]
            assert original["word_readout"]["features"] == changed["word_readout"]["features"] == collected["word_readout"]["features"]
            assert changed["word_readout"]["features"] == changed["dynamics"]["h"] + changed["dynamics"]["key"]
            for name in ("concept_vote", "boundary_vote", "used_concept"):
                assert original[name] == changed[name], name
    assert (linear, frequency) == frozen and model.fingerprint() == before


def test_v208_autonomous_consumed_readout_cannot_read_annotation_or_future_labels(model):
    before = model.fingerprint()
    head = _v208_bank_readout(model.memory, "frequency")
    options = dict(detailed=False, context_policy="uniform", state_policy="consumed_word", word_readout=head,
                   readout_weight=.5, oracle_boundary=False, max_steps=4, lambda_val=0., use_depletion_bonus=False)
    left = observe(model, [model.training_documents[0]], "autonomous", **options)
    right = observe(model, [[Token("FuturePoison", "never", "ADV", "neg", 99, "MOD", "WDT")]], "autonomous", **options)
    assert left["documents"][0]["predictions"] == right["documents"][0]["predictions"]
    assert left["documents"][0]["termination"] == right["documents"][0]["termination"]
    assert left["transitions"] == right["transitions"]
    assert len(left["rows"]) == len(right["rows"])
    for a, b in zip(left["rows"], right["rows"]):
        for name in ("causal_state_sha256", "prediction", "top3", "boundary_vote"):
            assert a[name] == b[name], name
        assert a["word_readout"]["features"] == b["word_readout"]["features"]
    assert model.fingerprint() == before


@pytest.fixture
def rekey_bank():
    # Repeated fields/keys form multi-record nodes; documents contribute real edges.
    keys = np.zeros((6, 128))
    keys[[0, 2], 0] = 1.
    keys[1, 1] = 1.
    keys[[3, 5], 2] = 1.
    keys[4, 0] = -1.
    records = [
        Record(Token("alpha", "alpha", "NOUN", "nsubj", 2, "SUBJ"), "SUBJ", 0, "NONE",
               document=0, position=0),
        Record(Token("beta", "beta", "VERB", "root", 0, "PRED"), "PRED", 1, "NONE",
               state="SUBJ", action="SWAP", document=0, position=1),
        Record(Token("alpha", "alpha", "NOUN", "obj", 2, "OBJ"), "SUBJ", 0, "NONE",
               state="PRED", depth=1, action="POP", document=0, position=2),
        Record(diagnostic.EOS_TOKEN, "EOS", NONE, "EOS", state="BOUNDARY", document=0, position=3),
        Record(Token("gamma", "gamma", "NOUN"), "MOD", 2, "NONE", document=1, position=0),
        Record(diagnostic.EOS_TOKEN, "EOS", NONE, "EOS", state="MOD", document=1, position=1),
    ]
    return Memory(keys, records, Config(index_backend="ivfpq", k_mem=2, n_rare=99, index_iterations=1))


@pytest.mark.parametrize("cancel", [False, True])
def test_v209_rekey_preserves_metadata_topology_and_reduces_normalized_members(rekey_bank, cancel):
    bank = rekey_bank
    before = bank.fingerprint()
    records = [asdict(record) for record in bank.records]
    graph = [dict(edge) for edge in bank.graph]
    field_counts = [[dict(field) for field in node.field_counts] for node in bank.nodes]
    new_keys = np.zeros_like(bank.keys)
    new_keys[0, 3], new_keys[1, 4], new_keys[2, 3 if cancel else 5] = 2., 3., -7. if cancel else 7.
    new_keys[3, 6], new_keys[4, 7], new_keys[5, 8] = 11., 13., 17.
    expected_keys = new_keys / np.linalg.norm(new_keys, axis=1, keepdims=True)
    view = diagnostic.RekeyedMemory(bank, new_keys)
    assert isinstance(view, Memory)
    np.testing.assert_array_equal(view.keys, expected_keys)
    np.testing.assert_array_equal(view.E.keys, expected_keys)
    assert [asdict(record) for record in view.records] == records
    assert view.E.records == bank.E.records == view.records
    assert view.config == bank.config and view.vocabulary == bank.vocabulary
    assert dict(view.tokens) == dict(bank.tokens)
    assert [dict(rank) for rank in view._field_ranks] == [dict(rank) for rank in bank._field_ranks]
    for name in ("counts", "first_records", "record_nodes"):
        np.testing.assert_array_equal(getattr(view.S, name), getattr(bank.S, name))
    assert [dict(edge) for edge in view.graph] == graph
    assert [[dict(field) for field in node.field_counts] for node in view.nodes] == field_counts
    assert bank.S.record_nodes[0] == bank.S.record_nodes[2]
    assert bank.S.record_nodes[3] == bank.S.record_nodes[5]
    for node_id, node in enumerate(view.nodes):
        total = expected_keys[bank.S.record_nodes == node_id].sum(axis=0)
        expected = total / np.linalg.norm(total) if np.linalg.norm(total) else np.zeros(128)
        np.testing.assert_allclose(view.S.prototypes[node_id], expected, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(node.prototype, view.S.prototypes[node_id])
        assert (node.count, node.first_record) == (bank.nodes[node_id].count, bank.nodes[node_id].first_record)
    if cancel:
        np.testing.assert_array_equal(view.nodes[int(bank.S.record_nodes[0])].prototype, np.zeros(128))
    # Both input and original storage remain independent of the diagnostic E keys.
    assert not np.shares_memory(view.keys, new_keys)
    assert not np.shares_memory(view.keys, bank.keys)
    view_before = view.fingerprint()
    new_keys[:] = 99.
    assert view.fingerprint() == view_before != before
    assert view.report["origin_fingerprint"] == before
    assert bank.fingerprint() == before


@pytest.mark.parametrize("identity", [False, True])
def test_v209_rekey_E_S_arrays_and_topology_are_readonly(rekey_bank, identity):
    from dataclasses import FrozenInstanceError

    view = diagnostic.RekeyedMemory(rekey_bank, rekey_bank.keys if identity else -rekey_bank.keys)
    arrays = [view.keys, view.E.keys, view.S.prototypes, view.S.counts, view.S.first_records,
              view.S.record_nodes, *(node.prototype for node in view.nodes)]
    for array in arrays:
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.flat[0] = 0
    with pytest.raises(FrozenInstanceError):
        view.records[0].position = 999
    with pytest.raises(TypeError):
        view.graph[0][0] = 999
    with pytest.raises(TypeError):
        view.nodes[0].field_counts[0]["alpha"] = 999


@pytest.mark.parametrize("semantic", [None, False, True])
@pytest.mark.parametrize("previous", [None, 0])
def test_v209_identity_rekey_matches_every_retrieval_field_and_stable_ties(rekey_bank, semantic, previous):
    bank = rekey_bank
    before = bank.fingerprint()
    view = diagnostic.RekeyedMemory(bank, bank.keys.copy())
    np.testing.assert_array_equal(view.keys, bank.keys)
    np.testing.assert_array_equal(view.S.prototypes, bank.S.prototypes)
    for query in (np.zeros(128), bank.keys[0], bank.keys[1], np.arange(1., 129.)):
        expected = bank.retrieve(query, previous_node=previous, use_semantic=semantic, force_exact=True)
        actual = view.retrieve(query, previous_node=previous, use_semantic=semantic)
        for field in fields(expected):
            left, right = getattr(actual, field.name), getattr(expected, field.name)
            if isinstance(right, np.ndarray):
                np.testing.assert_array_equal(left, right)
            else:
                assert left == right, field.name
        for left, right in zip(actual.probabilities, expected.probabilities):
            assert list(left.items()) == list(right.items())
    tied = view.retrieve(np.zeros(128), use_semantic=True)
    assert tied.indices.tolist() == [0, 1]
    assert tied.prediction[0] == "alpha"
    assert tied.p_e[0] == {"alpha": .5, "beta": .5}
    assert tied.node == int(bank.S.record_nodes[0])
    assert view.retrieve(bank.keys[0], use_semantic=False).indices.tolist() == [0, 2]
    assert bank.fingerprint() == before


def test_v209_changed_keys_change_exact_E_and_nearest_S_without_reclustering(rekey_bank):
    bank = rekey_bank
    query = bank.keys[0]
    new_keys = -bank.keys.copy()
    view = diagnostic.RekeyedMemory(bank, new_keys)
    original = bank.retrieve(query, use_semantic=True, force_exact=True)
    changed = view.retrieve(query, use_semantic=True)
    assert original.indices.tolist() == [0, 2]
    assert original.prediction[0] == "alpha" and original.node == int(bank.S.record_nodes[0])
    expected_order = sorted(range(len(new_keys)), key=lambda i: (-float(new_keys[i] @ query), i))[:2]
    assert changed.indices.tolist() == expected_order == [4, 1]
    assert changed.prediction[0] == "gamma" and changed.node == int(bank.S.record_nodes[4])
    expected_node = min(range(len(view.nodes)), key=lambda i: (-float(view.S.prototypes[i] @ query),
                                                               int(bank.S.first_records[i])))
    assert changed.node == expected_node != original.node
    assert changed.p_e[0]["gamma"] > .5 and changed.p_e != original.p_e
    assert changed.route == original.route == "global"
    np.testing.assert_array_equal(view.S.record_nodes, bank.S.record_nodes)
    assert view.graph == bank.graph


def test_v209_rekey_has_no_ANN_validation_or_serialization_path(rekey_bank, monkeypatch):
    from ziwago.v2_spec.memory import IVFPQ

    bank = rekey_bank
    bank._validation.update(status="passed", passed=True)
    assert bank.effective_backend == "ivfpq"
    before, validation_before = bank.fingerprint(), deepcopy(bank._validation)

    def forbidden(*args, **kwargs):
        pytest.fail("Exact-only rekeying attempted ANN build/search, validation, serialization or reclustering")

    monkeypatch.setattr(IVFPQ, "fit", forbidden)
    monkeypatch.setattr(IVFPQ, "search", forbidden)
    monkeypatch.setattr(Memory, "__init__", forbidden)
    monkeypatch.setattr(Memory, "validate_index", forbidden)
    monkeypatch.setattr(Memory, "state_dict", forbidden)
    view = diagnostic.RekeyedMemory(bank, -bank.keys)
    assert view.effective_backend == "exact"
    assert not hasattr(view, "index")
    view.retrieve(bank.keys[0])
    view.retrieve(bank.keys[0], force_exact=True)
    for flag in (False, None, 0, 1, np.bool_(True)):
        with pytest.raises(ValueError):
            view.retrieve(bank.keys[0], force_exact=flag)
    with pytest.raises(ValueError, match="ANN"):
        view.index_neighbors(bank.keys[0])
    with pytest.raises(ValueError, match="ANN"):
        view.validate_index(bank.keys[:1])
    with pytest.raises(ValueError, match="unsavable"):
        view.state_dict()
    report = view.report
    assert not report["index_valid_for_reindexed_keys"] and report["effective_backend"] == "exact"
    assert report["telemetry"].get("index_queries", 0) == 0
    assert report["telemetry"]["exact_queries"] == 2
    json.dumps(report, allow_nan=False)
    assert bank.fingerprint() == before and bank._validation == validation_before


@pytest.mark.parametrize("invalid", ["empty", "missing_row", "wrong_width", "nan", "infinity", "complex", "boolean"])
def test_v209_rekey_rejects_invalid_key_arrays_without_touching_source(rekey_bank, invalid):
    keys = rekey_bank.keys.copy()
    if invalid == "empty":
        keys = keys[:0]
    elif invalid == "missing_row":
        keys = keys[:-1]
    elif invalid == "wrong_width":
        keys = keys[:, :-1]
    elif invalid in {"nan", "infinity"}:
        keys[0, 0] = np.nan if invalid == "nan" else np.inf
    elif invalid == "complex":
        keys = keys.astype(complex)
    else:
        keys = keys.astype(bool)
    before = rekey_bank.fingerprint()
    with pytest.raises(ValueError):
        diagnostic.RekeyedMemory(rekey_bank, keys)
    assert rekey_bank.fingerprint() == before


def test_v209_key_replay_matches_plain_canonical_state_without_retrieval_or_fit(model, monkeypatch):
    from ziwago.v2_spec.memory import IVFPQ
    from ziwago.v2_spec.state import Vocabulary

    before, bank_before = model.fingerprint(), model.memory.fingerprint()
    documents = [*model.training_documents, [Token("UnseenSurface", "dog", "NOUN", role="SUBJ")]]
    poisoned = [[replace(token, lemma="never", upos="ADV", deprel="neg", head=99, role="OBJ", xpos="WDT")
                 for token in doc] for doc in documents]
    expected = []
    for document in documents:
        state = State(model.vectors, model.automaton, model.config)
        for token in document:
            expected.append(state.key())
            lexical = model.vocabulary.tokens.get(token.text, Token(token.text, token.text.lower(), "X"))
            state.advance(lexical, boundary=token.text in diagnostic.HARD)
            state.last_word = token.text
        expected.append(state.key())

    def forbidden(*args, **kwargs):
        pytest.fail("Causal key replay used retrieval, refitting, a rebuilt vocabulary, or checkpoint IO")

    monkeypatch.setattr(Memory, "retrieve", forbidden)
    monkeypatch.setattr(Memory, "exact_neighbors", forbidden)
    monkeypatch.setattr(Memory, "index_neighbors", forbidden)
    monkeypatch.setattr(FrontierModel, "fit", forbidden)
    monkeypatch.setattr(FrontierModel, "load", forbidden)
    monkeypatch.setattr(type(model.automaton), "fit", forbidden)
    monkeypatch.setattr(Vocabulary, "__init__", forbidden)
    monkeypatch.setattr(IVFPQ, "fit", forbidden)
    monkeypatch.setattr(diagnostic, "fit_word_readout", forbidden)
    actual = diagnostic.consumed_word_bank_keys(model, documents)
    other = diagnostic.consumed_word_bank_keys(model, poisoned)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(other, expected)
    assert actual.shape == (sum(len(doc) + 1 for doc in documents), model.config.d_z)
    assert not actual.flags.writeable
    with pytest.raises(ValueError):
        actual[0, 0] = 999.
    candidate = diagnostic.causal_key_model(model)
    assert candidate is not model and candidate.memory is not model.memory
    assert candidate.vectors is model.vectors and candidate.automaton is model.automaton
    assert candidate.vocabulary is model.vocabulary and candidate.config is model.config
    assert candidate.training_documents == model.training_documents
    np.testing.assert_allclose(candidate.memory.keys, actual[:len(model.memory.records)], rtol=0, atol=1e-15)
    assert candidate.memory.records == model.memory.records
    assert model.fingerprint() == before and model.memory.fingerprint() == bank_before


@pytest.mark.parametrize("position", [0, 1, 2, 3])
def test_v209_bank_keys_ignore_current_and_future_surface_but_respond_after_consumption(model, position):
    dogs, sing, punctuation = model.training_documents[0]
    birds = model.training_documents[1][0]
    shared = [dogs, sing, punctuation][:position]
    left_doc = [*shared, dogs, sing]
    right_doc = [*shared, birds, punctuation, Token("FutureOnly", "never", "ADV")]
    # Intentionally not causal_key_model: these counterfactual documents are not bank records.
    left = diagnostic.consumed_word_bank_keys(model, [left_doc])
    right = diagnostic.consumed_word_bank_keys(model, [right_doc])
    np.testing.assert_array_equal(left[:position + 1], right[:position + 1])
    assert np.linalg.norm(left[position + 1] - right[position + 1]) > 1e-8
    prefix = diagnostic.consumed_word_bank_keys(model, [shared])
    # A terminal EOS query is still the pre-consumption query for any continuation.
    np.testing.assert_array_equal(prefix, left[:position + 1])


def test_v209_bank_replay_starts_fresh_per_document_and_retains_boundary_until_next_word(model, monkeypatch):
    dogs, sing, punctuation = model.training_documents[0]
    birds = model.training_documents[1][0]
    document = [dogs, sing, punctuation, birds]
    documents = [document, [punctuation], []]
    captured, advances = [], []
    original_key, original_advance = diagnostic.ConsumedWordState.key, diagnostic.ConsumedWordState.advance

    def capture_key(state):
        key = original_key(state)
        # ObservedState.advance also reads old_key; only capture explicit replay queries.
        if not getattr(state, "_inside_rekey_test_advance", False):
            captured.append((state, deepcopy(state_payload(state)), key.copy()))
        return key

    def capture_advance(state, token, **kwargs):
        advances.append(token.text)
        state._inside_rekey_test_advance = True
        try:
            return original_advance(state, token, **kwargs)
        finally:
            state._inside_rekey_test_advance = False

    monkeypatch.setattr(diagnostic.ConsumedWordState, "key", capture_key)
    monkeypatch.setattr(diagnostic.ConsumedWordState, "advance", capture_advance)
    keys = diagnostic.consumed_word_bank_keys(model, documents)
    assert advances == ["Dogs", "sing", ".", "Birds", "."] and "EOS" not in advances
    assert len(captured) == len(keys) == 8
    assert len({id(captured[i][0]) for i in (0, 5, 7)}) == 3
    for i in (0, 5, 7):
        state = captured[i][1]
        assert state["r"] == "START" and state["absolute_pos"] == 0
        assert not state["boundary_pending"] and state["last_word"] is None
        np.testing.assert_array_equal(keys[i], keys[0])
    pending = captured[3][1]
    assert pending["boundary_pending"] and pending["r"] == "BOUNDARY"
    assert pending["absolute_pos"] == 3 and pending["last_word"] == "."
    assert pending["counters"].get("boundary_reset", 0) == 0
    assert not np.array_equal(keys[3], keys[0])
    after = captured[4][1]
    assert not after["boundary_pending"] and after["absolute_pos"] == 4
    assert after["length"] == 1 and after["last_word"] == "Birds"
    assert after["counters"]["boundary_reset"] == 1
    # Reset occurs while consuming Birds, not before its query or at the EOS query.
    independent = State(model.vectors, model.automaton, model.config)
    independent.advance(model.vocabulary.tokens["Birds"], boundary=False)
    np.testing.assert_array_equal(keys[4], independent.key())
    terminal = captured[6][1]
    assert terminal["boundary_pending"] and terminal["r"] == "BOUNDARY"
    assert terminal["counters"].get("eos_reset", 0) == 0
    assert terminal["counters"].get("boundary_reset", 0) == 0


@pytest.mark.parametrize("mismatch", ["order", "position", "document", "surface", "missing_EOS", "extra_record",
                                      "document_order", "embedded_EOS"])
def test_v209_causal_model_rejects_record_alignment_before_replay(model, monkeypatch, mismatch):
    from types import SimpleNamespace

    records, documents = list(model.memory.records), [list(doc) for doc in model.training_documents]
    if mismatch == "order":
        records[0], records[1] = records[1], records[0]
    elif mismatch == "position":
        records[0] = replace(records[0], position=1)
    elif mismatch == "document":
        records[0] = replace(records[0], document=1)
    elif mismatch == "surface":
        records[0] = replace(records[0], token=documents[1][0])
    elif mismatch == "missing_EOS":
        records.pop()
    elif mismatch == "extra_record":
        records.append(records[-1])
    elif mismatch == "document_order":
        documents.reverse()
    else:
        # Even artificially aligned records may not authorize an embedded EOS.
        documents[0][0] = diagnostic.EOS_TOKEN
        records[0] = replace(records[0], token=diagnostic.EOS_TOKEN)
    owner = SimpleNamespace(training_documents=documents, memory=SimpleNamespace(records=tuple(records)))

    def forbidden(*args, **kwargs):
        pytest.fail("Mismatched records reached causal replay or rekeying")

    monkeypatch.setattr(diagnostic, "consumed_word_bank_keys", forbidden)
    monkeypatch.setattr(diagnostic, "RekeyedMemory", forbidden)
    with pytest.raises(ValueError, match="ordered train documents"):
        diagnostic.causal_key_model(owner)


@pytest.mark.parametrize("reroute", [False, True])
def test_v209_real_teacher_forcing_preserves_h_key_and_state_across_causal_rekey(model, reroute):
    from copy import copy

    original = copy(model)
    if reroute:
        # Deliberately bad but valid frozen keys: START points at the final EOS node.
        # Real Memory/Decoder routing, not a mocked node or mocked transition.
        start = State(model.vectors, model.automaton, model.config).key()
        keys = np.tile(-start, (len(model.memory.records), 1))
        keys[-1] = start
        original.memory = Memory(keys, model.memory.records, replace(model.config, index_iterations=1, n_rare=99))
    before, source_before = model.fingerprint(), original.fingerprint()
    causal = diagnostic.causal_key_model(original)
    causal_before = causal.fingerprint()
    options = dict(detailed=False, context_policy="uniform", state_policy="consumed_word",
                   capture_readout=True, capture_dynamics=True, lambda_val=0., use_depletion_bonus=False)
    left = observe(original, model.training_documents, "teacher_forcing", **options)
    right = observe(causal, model.training_documents, "teacher_forcing", **options)
    assert len(left["rows"]) == len(right["rows"]) == sum(len(doc) + 1 for doc in model.training_documents)
    assert left["transitions"] == right["transitions"]
    for a, b in zip(left["rows"], right["rows"]):
        for name in ("document", "position", "causal_state_sha256", "state", "depth", "length", "predicate", "n_r"):
            assert a[name] == b[name], name
        assert a["word_readout"]["features"] == b["word_readout"]["features"]
        for name in ("h", "key"):
            np.testing.assert_array_equal(a["dynamics"][name], b["dynamics"][name])
    if reroute:
        assert left["rows"][0]["node"] != right["rows"][0]["node"]
        assert any(a["previous_node"] != b["previous_node"] for a, b in zip(left["rows"], right["rows"]))
    # A recurrent hash includes previous_node; it need not survive changed routing.
    assert model.fingerprint() == before and original.fingerprint() == source_before
    assert causal.fingerprint() == causal_before


def test_v209_pure_E_probe_pairs_identical_queries_and_bypasses_semantics_context_and_scorer(rekey_bank, monkeypatch):
    original, causal = rekey_bank, diagnostic.RekeyedMemory(rekey_bank, -rekey_bank.keys)
    queries = [original.keys[0].tolist(), original.keys[2].tolist(), original.keys[3].tolist(), np.zeros(128).tolist()]
    rows = [{"document": i // 2, "position": i % 2, "gold": gold,
             "previous_node": 999, "prediction": "POISON", "gold_mixed_mass": 999.,
             "context": {"gold_context_mass": 999.},
             "word_readout": {"features": [999.] * original.config.d_hidden + query,
                              "gold_retrieval_mass": 999.}}
            for i, (query, gold) in enumerate(zip(queries, ("alpha", "gamma", "EOS", "absent")))]
    frozen = deepcopy(rows)
    before = original.fingerprint(), causal.fingerprint()
    expected = {name: [bank.retrieve(query, use_semantic=False, force_exact=True) for query in queries]
                for name, bank in (("original", original), ("causal", causal))}
    calls = {"original": [], "causal": []}

    def watched(name, retrieve):
        def run(key, previous_node=None, use_semantic=None, force_exact=False):
            assert previous_node is None and use_semantic is False and force_exact is True
            calls[name].append(np.asarray(key).copy())
            return retrieve(key, previous_node, use_semantic, force_exact)
        return run

    def forbidden(*args, **kwargs):
        pytest.fail("Pure E geometry probe invoked semantic, context or decoder scoring")

    monkeypatch.setattr(original, "retrieve", watched("original", original.retrieve))
    monkeypatch.setattr(causal, "retrieve", watched("causal", causal.retrieve))
    monkeypatch.setattr(Memory, "_nearest_node", forbidden)
    monkeypatch.setattr(Memory, "node_probabilities", forbidden)
    monkeypatch.setattr(ContextMemory, "retrieve", forbidden)
    monkeypatch.setattr(Decoder, "scores", forbidden)
    report = diagnostic.key_geometry_probe(original, causal, rows)
    for name in ("original", "causal"):
        np.testing.assert_array_equal(calls[name], queries)
        for i, (sample, wanted) in enumerate(zip(report["rows"], expected[name])):
            assert (sample["document"], sample["position"], sample["gold"]) == (
                rows[i]["document"], rows[i]["position"], rows[i]["gold"])
            assert sample[name] == {"indices": wanted.indices.tolist(), "prediction": wanted.prediction[0],
                                    "gold_mass": wanted.p_e[0].get(rows[i]["gold"], 0.),
                                    "nearest_cosine": float(wanted.similarities[0])}
    assert report["rows"][0]["original"]["prediction"] == "alpha"
    assert report["rows"][0]["causal"]["prediction"] == "gamma"
    assert report["summary"] == {
        "original": {"all": {"positions": 4, "supported": 2, "correct": 2},
                     "non_EOS": {"positions": 3, "supported": 1, "correct": 1},
                     "EOS": {"positions": 1, "supported": 1, "correct": 1}},
        "causal": {"all": {"positions": 4, "supported": 1, "correct": 1},
                   "non_EOS": {"positions": 3, "supported": 1, "correct": 1},
                   "EOS": {"positions": 1, "supported": 0, "correct": 0}}}
    assert rows == frozen and (original.fingerprint(), causal.fingerprint()) == before
    json.dumps(report, allow_nan=False)


def test_v209_feature_report_matches_direct_standardized_logits_without_mutation(monkeypatch):
    features = [[2., -1., 8., 3.], [4., 3., 6., -1.], [-2., 1., 10., 5.], [0., -3., 4., 1.]]
    rows = [{"word_readout": {"features": row}, "prediction": "poison", "gold": None} for row in features]
    head = {"kind": "linear", "words": ["beta", "EOS", "alpha"],
            "mean": [1., -1., 6., 1.], "scale": [2., .5, 4., 2.],
            "weights": [[1., -2., .5], [-.25, 1., 2.], [3., .5, -1.], [-1., 2., .25]],
            "bias": [.75, 1.25, -.5]}
    frozen = deepcopy((rows, head))
    effects = [[math.fsum((x[j] - head["mean"][j]) / head["scale"][j] * head["weights"][j][k]
                         for j in range(4)) / 2. for k in range(3)] for x in features]
    logits = [[value + head["bias"][k] for k, value in enumerate(row)] for row in effects]
    winners = [head["words"][max(range(3), key=lambda k: row[k])] for row in logits]
    non_eos = [head["words"][max((0, 2), key=lambda k: row[k])] for row in logits]
    ranges = [max(row) - min(row) for row in effects]
    deviations = [math.sqrt(math.fsum((v - math.fsum(row) / 3.) ** 2 for v in row) / 3.) for row in effects]

    def forbidden(*args, **kwargs):
        pytest.fail("Feature report refit a head or conflated raw logits with decoder scoring")

    monkeypatch.setattr(diagnostic, "fit_word_readout", forbidden)
    monkeypatch.setattr(Decoder, "scores", forbidden)
    result = diagnostic.word_readout_feature_report(rows, head)
    assert result["positions"] == 4 and result["bias_logit_range"] == 1.75
    assert result["raw_head_winner_counts"] == dict(Counter(winners))
    assert result["raw_non_EOS_winner_counts"] == dict(Counter(non_eos))
    assert result["bias_winner"] == "EOS" and result["bias_non_EOS_winner"] == "beta"
    assert result["raw_argmax_changed_vs_bias"] == sum(word != "EOS" for word in winners)
    assert result["raw_non_EOS_argmax_changed_vs_bias"] == sum(word != "beta" for word in non_eos)
    for name, values in (("feature_logit_range", ranges), ("feature_logit_std", deviations)):
        summary = result[name]
        assert summary["n"] == 4
        assert summary["min"] == pytest.approx(min(values))
        assert summary["max"] == pytest.approx(max(values))
        assert summary["mean"] == pytest.approx(math.fsum(values) / 4)
        for label, q in (("p10", .1), ("median", .5), ("p90", .9)):
            assert summary[label] == pytest.approx(float(np.quantile(values, q)))
    assert (rows, head) == frozen
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("kind", ["zero_W", "bias_dominated", "informative"])
def test_v209_feature_report_distinguishes_zero_weights_bias_dominance_and_informative_features(kind):
    rows = [{"word_readout": {"features": x}} for x in ([2., 0.], [-2., 0.], [0., 0.])]
    head = {"kind": "linear", "words": ["EOS", "alpha", "beta"],
            "mean": [0., 0.], "scale": [1., 1.],
            "weights": [[0., 2., -2.], [0., 0., 0.]], "bias": [1., 0., 0.]}
    if kind == "zero_W":
        head["weights"] = [[0., 0., 0.], [0., 0., 0.]]
    elif kind == "bias_dominated":
        head["bias"] = [100., 50., 0.]
    frozen = deepcopy((rows, head))
    result = diagnostic.word_readout_feature_report(rows, head)
    assert result["bias_winner"] == "EOS" and result["bias_non_EOS_winner"] == "alpha"
    if kind == "informative":
        assert result["raw_head_winner_counts"] == {"alpha": 1, "beta": 1, "EOS": 1}
        assert result["raw_non_EOS_winner_counts"] == {"alpha": 2, "beta": 1}
        assert result["raw_argmax_changed_vs_bias"] == 2
        assert result["raw_non_EOS_argmax_changed_vs_bias"] == 1
    else:
        assert result["raw_head_winner_counts"] == {"EOS": 3}
        assert result["raw_non_EOS_winner_counts"] == {"alpha": 3}
        assert result["raw_argmax_changed_vs_bias"] == result["raw_non_EOS_argmax_changed_vs_bias"] == 0
    if kind == "zero_W":
        assert result["feature_logit_range"]["max"] == result["feature_logit_std"]["max"] == 0.
    else:
        assert result["feature_logit_range"]["max"] == pytest.approx(4 * math.sqrt(2))
        assert result["feature_logit_std"]["max"] > 0.
    assert (rows, head) == frozen


def _v209_fitted_heads(model):
    rows = diagnostic.collect_word_readout_rows(model, model.training_documents)
    words = list(model.memory.vocabulary[0])
    linear = diagnostic.fit_word_readout(rows, words, epochs=6)
    shuffled = diagnostic.fit_word_readout(rows, words, epochs=6, shuffle_seed=1)
    prior = diagnostic.fit_word_readout(rows, words, kind="frequency", epochs=0)
    return rows, words, linear, shuffled, prior


def test_v209_runner_full_matrix_controls_replay_and_scrubbing(model, monkeypatch):
    documents = model.training_documents
    rows, words, readout, shuffled, prior = _v209_fitted_heads(model)
    weight = .5
    before = model.fingerprint()
    frozen = deepcopy((readout, shuffled))
    assert readout["bias"] != prior["bias"]

    def forbidden(*args, **kwargs):
        pytest.fail("Causal runner refit a head, rebuilt a bank or saved a checkpoint")

    monkeypatch.setattr(diagnostic, "fit_word_readout", forbidden)
    monkeypatch.setattr(diagnostic, "prepare_word_readout", forbidden)
    monkeypatch.setattr(Memory, "__init__", forbidden)
    monkeypatch.setattr(FrontierModel, "save", forbidden)
    report = diagnostic.run_causal_key_probe(model, documents, readout, weight, shuffled_readout=shuffled)
    kinds = ("no_head", "linear", "matched_bias", "shuffled")
    assert report["diagnostic_version"] == "2.0.9-causal-key-probe"
    assert set(report["runs"]) == {f"{bank}_{kind}" for bank in ("original", "causal") for kind in kinds}
    expected_positions = sum(len(doc) + 1 for doc in documents)
    assert len(report["replay_rows"]["original"]) == len(report["replay_rows"]["causal"]) == expected_positions
    common = dict(detailed=False, lambda_val=0., use_depletion_bonus=False, context_policy="uniform",
                  state_policy="consumed_word", capture_readout=True)
    base = observe(model, documents, "teacher_forcing", **common)
    bias_head = {"kind": "frequency", "words": words, "bias": readout["bias"]}
    prior_head = {"kind": "frequency", "words": words, "bias": prior["bias"]}
    for bank in ("original", "causal"):
        replay = report["replay_rows"][bank]
        assert report["likelihood"][f"{bank}_no_head"] == diagnostic.word_readout_likelihood(replay)
        assert report["likelihood"][f"{bank}_linear"] == diagnostic.word_readout_likelihood(replay, readout, weight)
        assert report["likelihood"][f"{bank}_matched_bias"] == diagnostic.word_readout_likelihood(replay, bias_head, weight)
        assert report["likelihood"][f"{bank}_shuffled"] == diagnostic.word_readout_likelihood(replay, shuffled, weight)
        for kind in kinds:
            name = f"{bank}_{kind}"
            assert report["trajectory_agreement"][name] == {
                "shared_positions": expected_positions, "missing_replay_positions": 0, "different_shared_states": 0}
            run_rows = report["runs"][name]["rows"]
            assert len(run_rows) == expected_positions
            for row, expected in zip(run_rows, replay):
                assert (row["document"], row["position"]) == (expected["document"], expected["position"])
                assert row["causal_state_sha256"] == expected["causal_state_sha256"]
                assert row["word_readout"]["features"] == expected["word_readout"]["features"]
                assert row["previous_node"] == expected["previous_node"]
                assert row["word_readout"]["gold_retrieval_mass"] == expected["word_readout"]["gold_retrieval_mass"]
            assert report["stopping"][name] == diagnostic.terminal_probe_metrics(report["runs"][name], documents)
    # matched_bias is the trained b, not the initial frequency prior.
    assert report["likelihood"]["original_matched_bias"] != diagnostic.word_readout_likelihood(
        report["replay_rows"]["original"], prior_head, weight)
    for a, b in zip(report["runs"]["original_no_head"]["rows"], base["rows"]):
        assert a["prediction"] == b["prediction"] and a["causal_state_sha256"] == b["causal_state_sha256"]
    for kind in kinds:
        for a, b in zip(report["runs"][f"original_{kind}"]["rows"], report["runs"][f"causal_{kind}"]["rows"]):
            assert a["causal_state_sha256"] == b["causal_state_sha256"]
            assert a["word_readout"]["features"] == b["word_readout"]["features"]
        assert report["paired_geometry"][kind] == diagnostic.paired_word_comparison(
            report["runs"][f"original_{kind}"], report["runs"][f"causal_{kind}"], documents, exclude_eos=True)
    for bank in ("original", "causal"):
        assert report["paired_features"][bank] == diagnostic.paired_word_comparison(
            report["runs"][f"{bank}_matched_bias"], report["runs"][f"{bank}_linear"], documents, exclude_eos=True)
    causal_view = diagnostic.causal_key_model(model)
    assert report["geometry"] == diagnostic.key_geometry_probe(
        model.memory, causal_view.memory, report["replay_rows"]["original"])
    assert report["readout_feature_report"] == diagnostic.word_readout_feature_report(
        report["replay_rows"]["original"], readout)
    assert report["bank"]["kind"] == "rekeyed_exact_only"
    assert report["bank"]["topology"] == "fixed_original_topology"
    for name, auto in report["autonomous"].items():
        generation = auto["generation"]
        assert generation["gold"] == [] and generation["steps"] <= 128
        for row in auto["rows"]:
            for field, value in row.items():
                if field == "gold" or field.startswith("gold_"):
                    assert value is None, (name, field)
            assert row["context"]["oracle_support"] is False
            assert row["word_readout"]["gold_retrieval_mass"] is None
            assert row["word_readout"]["gold_readout_mass"] is None
        assert auto["word_counts"] == dict(Counter(p[0] for p in generation["predictions"]))
        assert auto["copying"] == diagnostic.copying_metrics(generation["predictions"], documents)
    assert report["protocol"]["primary_SNN_changed"] is False
    assert report["protocol"]["test_evaluated"] is False
    assert report["protocol"]["not_acceptance"] is True
    assert report["protocol"]["weight"] == weight
    assert model.fingerprint() == before and (readout, shuffled) == frozen
    json.dumps(report, allow_nan=False)


def test_v209_runner_without_shuffled_has_six_variants(model):
    documents = model.training_documents
    _, _, readout, _, _ = _v209_fitted_heads(model)
    before = model.fingerprint()
    report = diagnostic.run_causal_key_probe(model, documents, readout, .95)
    kinds = ("no_head", "linear", "matched_bias")
    assert set(report["runs"]) == {f"{bank}_{kind}" for bank in ("original", "causal") for kind in kinds}
    assert set(report["paired_geometry"]) == set(kinds)
    assert not any(name.endswith("_shuffled") for name in report["runs"])
    assert not any(name.endswith("_shuffled") for name in report["likelihood"])
    assert model.fingerprint() == before
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("fault", ["frequency", "weight_high", "weight_bool", "weight_negative"])
def test_v209_runner_validates_readout_and_weight_before_replay(model, monkeypatch, fault):
    _, words, readout, _, _ = _v209_fitted_heads(model)

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid readout reached causal replay")

    monkeypatch.setattr(diagnostic, "causal_key_model", forbidden)
    monkeypatch.setattr(diagnostic, "collect_word_readout_rows", forbidden)
    monkeypatch.setattr(diagnostic, "observe", forbidden)
    if fault == "frequency":
        head = {"kind": "frequency", "words": words, "bias": readout["bias"]}
        with pytest.raises(ValueError, match="fitted linear readout"):
            diagnostic.run_causal_key_probe(model, model.training_documents, head, .5)
    else:
        weight = {"weight_high": 1.5, "weight_bool": True, "weight_negative": -.1}[fault]
        with pytest.raises(ValueError, match="readout_weight"):
            diagnostic.run_causal_key_probe(model, model.training_documents, readout, weight)


def test_v209_runner_rejects_causal_state_divergence(model, monkeypatch):
    _, _, readout, _, _ = _v209_fitted_heads(model)
    original_collect = diagnostic.collect_word_readout_rows

    def poisoned(view, documents):
        rows = original_collect(view, documents)
        if view is not model:
            rows[0]["word_readout"]["features"][0] += 1.
        return rows

    monkeypatch.setattr(diagnostic, "collect_word_readout_rows", poisoned)
    with pytest.raises(AssertionError, match="Rekeying changed the causal teacher state"):
        diagnostic.run_causal_key_probe(model, model.training_documents, readout, .5)

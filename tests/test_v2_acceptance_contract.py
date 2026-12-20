import ast
from pathlib import Path

import pytest

from ziwago.v2_spec.config import Config
from ziwago.v2_spec.data import load_cached_corpus


ROOT = Path(__file__).resolve().parents[1]


def test_v2_import_graph_never_owns_legacy_organism():
    banned = ("ziwago.organism", "ziwago_assistant", "train_ziwago", "neuroweave")
    for path in (ROOT / "ziwago/v2_spec").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [name.name for name in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            assert not any(module.startswith(banned) for module in modules), path


def test_modified_corpus_is_rejected_before_parsing(tmp_path):
    cache = tmp_path / "cache.json"
    cache.write_text('{"documents": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_cached_corpus(cache)


def test_amendments_are_part_of_runtime_report():
    report = Config.load().report()
    assert report["parameters"]["version"] == "2.0-implementation.22"
    contract = report["interpretations"]
    assert "146" in contract["key_dimension"]
    assert "subtract" in contract["eos_state_sign"]
    assert "h+B" in contract["hrr_pool"]
    assert "weight" in contract["valency_weights"] and "sigmoid" in contract["valency_weights"]
    assert "boundary_pending" in contract["boundary_eos_override"]
    assert "not structural closure" in contract["implicit_pop"]
    assert "inverse-frequency" in contract["action_class_weights"]
    assert "parent-frame role" in contract["action_parent_context"]
    assert "causal gold-replayed phi" in contract["action_training_context"]
    assert "gold role/action replay" in contract["memory_replay"]
    assert "candidate surface embedding" in contract["candidate_word_conditioning"]
    assert "gold-input warmup epoch" in contract["scheduled_sampling"]
    assert "concept-free" in contract["action_surface_context"]
    assert "not a demonstrated search speedup" in contract["semantic_cost"]
    assert report["assets_sha256"]["config_v2.0.yaml"]


@pytest.mark.parametrize("changes", [
    {"eta_r": float("nan")}, {"eta_dep": float("inf")}, {"max_steps": 1.5},
    {"eligibility_window": 0}, {"semantic_enabled": 1}, {"seed": -1},
    {"recall_min": 1.1}, {"rho_rec": -.1}, {"bootstrap_n": 0},
    {"scheduled_sampling_rate": 1.1},
    {"scheduled_sampling_rate": .1, "epochs": 1},
    {"scheduled_sampling_rate": .1, "automaton": "manual"},
])
def test_invalid_config_rejected_at_boundary(changes):
    with pytest.raises(ValueError):
        Config(**changes)


def test_scheduled_sampling_uses_bootstrap_memory_and_reports_actual_mix():
    from ziwago.v2_spec.model import FrontierModel
    from ziwago.v2_spec.state import Token

    document = [Token("Dogs", "dog", "NOUN", "nsubj", 2, "SUBJ"),
                Token("sing", "sing", "VERB", "root", 0, "PRED"),
                Token(".", ".", "PUNCT", "punct", 2, "BOUNDARY")]
    model = FrontierModel(Config(automaton="trained", index_backend="exact", epochs=2,
                                scheduled_sampling_rate=1.0, max_steps=8))
    report = model.fit([document])
    sampling = report["local_learning"]["scheduled_sampling"]
    assert sampling["warmup_epochs"] == 1
    assert sampling["bootstrap_memory"]["records"] == len(document) + 1
    assert sampling["epochs"][0]["active"] is False
    active = sampling["epochs"][1]
    assert active["prediction_attempts"] == len(document)
    assert active["predicted_tokens"] + sum(
        value for key, value in active.items() if key.startswith("fallback_")
    ) == active["prediction_attempts"]


@pytest.fixture
def small_model():
    from ziwago.v2_spec.model import FrontierModel
    from ziwago.v2_spec.state import Token
    documents = [[Token("Dogs", "dog", "NOUN", "nsubj", 2, "SUBJ"),
                  Token("sing", "sing", "VERB", "root", 0, "PRED"),
                  Token(".", ".", "PUNCT", "punct", 2, "BOUNDARY")]]
    model = FrontierModel(Config(automaton="manual", index_backend="exact", max_steps=8))
    model.fit(documents)
    return model, documents


def force_predictions(model, words, monkeypatch):
    from types import SimpleNamespace
    decoder = model._decoder()
    words = iter(words)

    def step(state, previous_node=None):
        word = next(words)
        token = model.vocabulary.tokens[word]
        role = {"Dogs": "SUBJ", "sing": "PRED", ".": "BOUNDARY", "EOS": "EOS"}[word]
        fields = (word, role, model.vocabulary.concept(token), "EOS" if word == "EOS" else "NONE")
        return fields, token, {"coverage": .95, "scores": {word: 0.0}, "diagnostics": {},
                               "retrieval": SimpleNamespace(route="global", node=None, entropy=None, agreement=None)}

    monkeypatch.setattr(decoder, "step", step)
    return decoder


def test_punctuation_mode_uses_predictions_not_gold(small_model, monkeypatch):
    model, docs = small_model
    decoder = force_predictions(model, ["Dogs"] * 4, monkeypatch)
    result = decoder.run(docs[0], oracle_boundary=False)
    assert result["diagnostics"]["gold_boundaries"] == 1
    assert result["diagnostics"]["predicted_boundaries"] == 0
    assert result["diagnostics"]["applied_boundaries"] == 0
    decoder = force_predictions(model, ["."] * 4, monkeypatch)
    result = decoder.run(docs[0], oracle_boundary=False)
    assert result["diagnostics"]["applied_boundaries"] == 3


def test_early_eos_is_not_automatically_premature(small_model, monkeypatch):
    model, docs = small_model
    decoder = force_predictions(model, ["Dogs", "sing", "EOS", "EOS"], monkeypatch)
    result = decoder.run(docs[0])
    assert result["counters"]["early_eos"] == 1
    assert result["counters"]["premature_eos"] == 0
    decoder = force_predictions(model, ["EOS"] * 4, monkeypatch)
    result = decoder.run(docs[0])
    assert result["counters"]["premature_eos"] == 2


def test_length_guard_and_budget_are_distinct(small_model):
    from ziwago.v2_spec.state import State
    model, _ = small_model
    state = State(model.vectors, model.automaton, model.config)
    state.length = model.config.l_max
    retrieval = model.memory.retrieve(state.key())
    scores, diagnostics = model._decoder().scores(state, retrieval)
    assert "BOUNDARY_CANDIDATE" in scores
    assert diagnostics["length_guard_hit"] == 1
    result = model.generate(max_steps=1)
    assert result["counters"]["budget_exhausted"] == 1
    assert result["counters"]["documents_without_eos"] == 1
    assert result["counters"].get("missing_eos", 0) == 0


def test_validation_uses_exact_predicted_trajectories(small_model, monkeypatch):
    model, docs = small_model
    original = model.memory.retrieve
    calls = []

    def capture(*args, **kwargs):
        calls.append(kwargs["force_exact"])
        return original(*args, **kwargs)

    monkeypatch.setattr(model.memory, "retrieve", capture)
    result = model.validate(docs)
    assert calls and all(calls)
    assert result["replay_modes"] == ["teacher_forcing", "autonomous"]
    assert not result["oracle_concept"] and not result["oracle_boundary"]


def test_stack_labels_are_versioned_and_no_clobber(small_model, tmp_path):
    model, _ = small_model
    target = tmp_path / "stack_labels_v2.0.csv"
    result = model.export_stack_labels(target)
    assert result["rows"] == 4
    assert result["version"] == model.config.version
    assert len(result["sha256"]) == 64
    with pytest.raises(FileExistsError):
        model.export_stack_labels(target)

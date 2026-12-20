"""Isolated vector contracts; corpus acceptance is measured by the UD runner."""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from types import SimpleNamespace
from urllib.error import URLError

import pytest
import yaml

from scripts import setup_data
import numpy as np
from ziwago.v1_spec.state import (
    CONTENT_ROLES, FixedVectors, GATES, LegacyPositionalKey, ManualAutomaton, NONE, OTHER,
    ROLES as STATE_ROLES, State, Token, TrainedAutomaton, Vocabulary, norm, roll_left,
)
from ziwago.v1_spec.memory import Memory, Record
from ziwago.v1_spec.decoder import Decoder, Valency
from ziwago.v1_spec.metrics import aggregate_seeds, calibrate_collisions, collision_metrics, retrieval_metrics

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "ziwago/v1_spec/assets"
ROLES = ("START", "SUBJ", "PRED", "OBJ", "IOBJ", "MOD", "NEG", "BOUNDARY", "EOS")
CLASSES = ("PUNCT", "NP", "VERB", "NEG", "MOD", "PREP", "AUX", "OTHER")
SENTENCE = (
    "1\tShe\tshe\tPRON\tPRP\t_\t2\tnsubj\t_\t_\n"
    "2\tsings\tsing\tVERB\tVBZ\t_\t0\troot\t_\t_\n"
    "3\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_\n\n"
)


@pytest.fixture
def table():
    with (ASSETS / "t_manual_v1.0.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 72
    mapping = {(row["state"], row["input_class"]): row["next_state"] for row in rows}
    assert len(mapping) == 72
    assert set(mapping) == {(r, c) for r in ROLES for c in CLASSES}
    assert all(value in ROLES for value in mapping.values())
    return mapping


def trace(table, classes):
    current, result = "START", []
    for input_class in classes:
        current = table[current, input_class]
        result.append(current)
    return result


def test_manual_table_is_exact_protocol_copy(table):
    protocol = (ROOT / "docs/PROTOCOL_V1.0.md").read_text(encoding="utf-8")
    for role in ROLES:
        match = re.search(r"^\| \*\*" + role + r"\*\* \| (.+) \|$", protocol, re.MULTILINE)
        assert match, role
        assert [table[role, c] for c in CLASSES] == [cell.strip() for cell in match[1].split("|")]


def test_manual_priorities():
    with (ASSETS / "t_manual_v1.0.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert set(rows[0]) == {"state", "input_class", "next_state", "notes"}
    assert {int(re.search(r"priority=(\d+)", row["notes"])[1]) for row in rows} == set(range(1, 10))


@pytest.mark.parametrize("filename", ["t_manual_v1.0.csv", "valency_v1.0.yaml"])
def test_reference_hash_is_read_from_docs(filename):
    reference = (ROOT / "docs/expected_hashes.md").read_text(encoding="utf-8")
    hashes = dict(re.findall(r"^([0-9a-f]{64})  (ziwago/v1_spec/assets/\S+)$", reference, re.MULTILINE))
    relative = "ziwago/v1_spec/assets/" + filename
    expected = [checksum for checksum, path in hashes.items() if path == relative]
    assert len(expected) == 1
    assert setup_data.digest(ASSETS / filename) == expected[0]
    assert (ASSETS / Path(filename).with_suffix(".sha256")).read_text(encoding="ascii").strip() == (
        expected[0] + "  " + filename
    )


def test_valency_contains_exact_user_overrides():
    valency = yaml.safe_load((ASSETS / "valency_v1.0.yaml").read_text(encoding="utf-8"))
    predicates = valency["predicates"]
    assert predicates["sleep"]["required"] == ["SUBJ"]
    assert predicates["see"]["required"] == ["SUBJ", "OBJ"]
    assert predicates["eat"]["required"] == ["SUBJ"]
    assert predicates["eat"]["optional"] == ["OBJ"]
    assert predicates["give"]["required"] == ["SUBJ", "OBJ"]
    assert predicates["give"]["optional"] == ["IOBJ"]
    assert predicates["give"]["notes"] == (
        "v1.0 deviation from §9: IOBJ optional due to manual automaton limitation; v1.1 will require IOBJ"
    )
    assert valency["fallback"] == {
        "required": ["SUBJ"], "eos_states": ["BOUNDARY", "PRED", "OBJ"], "allows_eos_after": True,
    }


@pytest.mark.parametrize("text,classes,expected", [
    ("The dog barked", ["NP", "VERB", "PUNCT"], ["SUBJ", "PRED", "BOUNDARY"]),
    ("The dog bit the man", ["NP", "VERB", "NP", "PUNCT"], ["SUBJ", "PRED", "OBJ", "BOUNDARY"]),
    ("She gave him the book", ["NP", "VERB", "NP", "NP", "PUNCT"],
     ["SUBJ", "PRED", "OBJ", "OBJ", "BOUNDARY"]),
    ("She did not sing", ["NP", "AUX", "NEG", "VERB", "PUNCT"],
     ["SUBJ", "PRED", "NEG", "PRED", "BOUNDARY"]),
    ("The man the dog bit", ["NP", "NP", "VERB", "PUNCT"], ["SUBJ", "SUBJ", "PRED", "BOUNDARY"]),
])
def test_manual_required_class_trace(table, text, classes, expected):
    actual = trace(table, classes)
    print(json.dumps({"scope": "literal table only; no Stanza/ValidEOS", "text": text,
                      "classes": classes, "expected": expected, "actual": actual}, ensure_ascii=False))
    assert actual == expected, "Protocol table conflicts with the required construction; do not repair the table silently"


def test_config_constants_and_dependency_parser():
    setup_data.load_config()


def test_config_rejects_wrong_dimension(tmp_path):
    config = yaml.safe_load(setup_data.CONFIG.read_text(encoding="utf-8"))
    config["d"] = 64
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="d=64"):
        setup_data.load_config(path)


def test_conllu_keeps_duplicate_sentences(tmp_path):
    path = tmp_path / "data.conllu"
    path.write_text(SENTENCE + SENTENCE, encoding="utf-8")
    sentences = setup_data.read_conllu(path)
    assert len(sentences) == 2
    assert sum(map(len, sentences)) == 6
    lemmas, concepts, missing = setup_data.vocabulary_counts(sentences)
    assert lemmas == {"she": 2, "sing": 2}
    assert concepts == {("she", "PRON"): 2, ("sing", "VERB"): 2}
    assert missing == 0


@pytest.mark.parametrize("bad", [
    "1\ttoo few\n",
    SENTENCE.replace("\t2\tnsubj", "\t8\tnsubj"),
    SENTENCE.replace("\t2\tnsubj", "\t1\tnsubj"),
    SENTENCE.replace("\t2\tnsubj", "\t0\troot"),
    SENTENCE.replace("\t0\troot", "\t0\tdep"),
    SENTENCE.replace("\tPRON\t", "\tINVALID\t"),
])
def test_conllu_rejects_invalid_input(tmp_path, bad):
    path = tmp_path / "bad.conllu"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError):
        setup_data.read_conllu(path)


def test_missing_gold_lemmas_are_counted_not_guessed(tmp_path):
    path = tmp_path / "missing.conllu"
    path.write_text(SENTENCE.replace("\tsing\t", "\t_\t"), encoding="utf-8")
    lemmas, concepts, missing = setup_data.vocabulary_counts(setup_data.read_conllu(path))
    assert missing == 1
    assert lemmas == {"she": 1}
    assert ("_", "VERB") not in concepts


def test_oov_uses_occurrences_not_types():
    assert setup_data.oov(Counter({"known": 7, "unknown": 3}), {"known"}) == {
        "unknown_tokens": 3, "tokens": 10, "rate": 0.3,
    }


def test_download_failure_is_explicit(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise URLError("offline")
    monkeypatch.setattr(setup_data, "urlopen", offline)
    target = tmp_path / "en_ewt-ud-train.conllu"
    with pytest.raises(RuntimeError, match="Required UD data unavailable.*offline"):
        setup_data.download_ud(target, "0" * 64)
    assert not target.exists()
    assert not list(tmp_path.glob("*.download"))


@pytest.mark.parametrize("valid", [True, False])
def test_download_verifies_hash_before_publish(tmp_path, monkeypatch, valid):
    payload = SENTENCE.encode()
    monkeypatch.setattr(setup_data, "urlopen", lambda *a, **k: io.BytesIO(payload))
    target = tmp_path / "en_ewt-ud-train.conllu"
    expected = hashlib.sha256(payload).hexdigest() if valid else "0" * 64
    if valid:
        setup_data.download_ud(target, expected)
        assert target.read_bytes() == payload
    else:
        with pytest.raises(RuntimeError, match="SHA256 mismatch"):
            setup_data.download_ud(target, expected)
        assert not target.exists()
    assert not list(tmp_path.glob("*.download"))


def test_compatibility_loader_restricts_paths_and_restores(tmp_path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"test fixture, never deserialized")
    calls = []
    original = lambda *args, **kwargs: calls.append((args, kwargs))
    torch = SimpleNamespace(load=original)
    manifest = {path.resolve(): setup_data.digest(path, "md5")}
    with pytest.raises(RuntimeError, match="injected failure"):
        with setup_data.trusted_stanza_load(torch, manifest):
            torch.load(path)
            assert calls[-1][1]["weights_only"] is False
            with pytest.raises(ValueError, match="Unverified model"):
                torch.load(tmp_path / "organism.pt")
            with pytest.raises(ValueError, match="only verified model paths"):
                torch.load(io.BytesIO(b"anything"))
            path.write_bytes(b"changed after verification")
            with pytest.raises(ValueError, match="Unverified model"):
                torch.load(path)
            raise RuntimeError("injected failure")
    assert torch.load is original
    assert len(calls) == 1


@pytest.fixture(scope="module")
def lexical():
    specs = {
        "The": ("the", "DET"), "the": ("the", "DET"),
        "dog": ("dog", "NOUN"), "man": ("man", "NOUN"), "book": ("book", "NOUN"),
        "barked": ("bark", "VERB"), "bit": ("bite", "VERB"), "saw": ("see", "VERB"),
        "She": ("she", "PRON"), "He": ("he", "PRON"), "him": ("he", "PRON"),
        "gave": ("give", "VERB"), "did": ("do", "AUX"), "not": ("not", "PART"),
        "sing": ("sing", "VERB"), "sings": ("sing", "VERB"), "sang": ("sing", "VERB"),
        "left": ("leave", "VERB"), "however": ("however", "ADV"),
        ".": (".", "PUNCT"), ",": (",", "PUNCT"),
    }
    return {text: Token(text, lemma, upos) for text, (lemma, upos) in specs.items()}


@pytest.fixture(scope="module")
def vocabulary(lexical):
    return Vocabulary([list(lexical.values()) * 10,
                       [Token(f"synthetic{i}", f"synthetic{i}", "NOUN") for i in range(260)]])


@pytest.fixture(scope="module")
def vectors(vocabulary):
    return FixedVectors(vocabulary, 42)


@pytest.mark.parametrize("text,expected,eos", [
    ("The dog barked .", ["SUBJ", "PRED", "BOUNDARY"], True),
    ("The dog bit the man .", ["SUBJ", "PRED", "OBJ", "BOUNDARY"], True),
    ("She gave him the book .", ["SUBJ", "PRED", "OBJ", "OBJ", "BOUNDARY"], True),
    ("She did not sing .", ["SUBJ", "PRED", "NEG", "PRED", "BOUNDARY"], True),
    ("She sings .", ["SUBJ", "PRED", "BOUNDARY"], True),
    ("The dog saw .", ["SUBJ", "PRED", "BOUNDARY"], False),
    ("The man the dog bit .", ["SUBJ", "SUBJ", "PRED", "BOUNDARY"], True),
    ("She , however , sings .", ["SUBJ", "PRED", "BOUNDARY"], True),
])
def test_manual_constructions_and_valid_eos(vectors, lexical, text, expected, eos):
    state, roles = State(vectors), []
    for word in text.split():
        update = state.advance(lexical[word])
        if word not in {"The", "the", ",", "however"}:
            roles.append(update["role"])
        if word == "however":
            assert not update["significant"]
    assert roles == expected
    assert Valency().valid_eos(state) is eos


def test_boundary_reset_between_clauses(vectors, lexical):
    state = State(vectors)
    for word in ("She", "sang", "."):
        state.advance(lexical[word])
    assert state.r == "BOUNDARY" and state.boundary_pending
    assert np.linalg.norm(state.h) > 0
    assert np.any(state.a == 0)
    assert np.linalg.norm(state.l) > 0
    assert Valency().valid_eos(state)
    state.advance(lexical["He"])
    assert not state.boundary_pending
    assert state.length == 1
    assert np.count_nonzero(state.a == 0) == 1
    assert state.predicate is None
    assert not Valency().valid_eos(state)
    state.advance(lexical["left"])
    state.advance(lexical["."])
    assert Valency().valid_eos(state)


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_trained_sov_without_bptt(vocabulary, lexical, seed):
    vectors = FixedVectors(vocabulary, seed)
    trained = TrainedAutomaton(vectors)
    initial_weights = {name: getattr(trained, name).copy() for name in ("W_1", "W_2")}
    sequence = [("START", "man", "SUBJ"), ("SUBJ", "dog", "OBJ"),
                ("OBJ", "bit", "PRED"), ("PRED", ".", "BOUNDARY")]
    transitions = [(r, lexical[w], vocabulary.concept(lexical[w]), target)
                   for r, w, target in sequence] * 512
    names = ("W_E", "P_l", "P_A", "P_B", "P_C", "W_A")
    before = [getattr(vectors, name).tobytes() for name in names]
    telemetry = trained.fit(transitions)
    state = State(vectors, trained)
    actual = [state.advance(lexical[word])["role"] for word in ("man", "dog", "bit", ".")]
    assert actual == ["SUBJ", "OBJ", "PRED", "BOUNDARY"]
    assert Valency().valid_eos(state)
    assert telemetry["updates"] == 20 * len(transitions)
    assert telemetry["learning_rate"] == 1e-2
    assert telemetry["gradient_clip"] == 1.0
    assert len(telemetry["loss_by_epoch"]) == 20
    assert telemetry["loss_by_epoch"][-1] <= telemetry["loss_by_epoch"][0] / 2
    assert telemetry["loss_halved"]
    assert len(telemetry["weight_norms_initial_and_epochs"]) == 21
    assert all(value > 0 for value in telemetry["weight_delta_norm"].values())
    for name, initial in initial_weights.items():
        actual = getattr(trained, name)
        assert not actual.flags.writeable
        assert telemetry["weight_delta_norm"][name] == pytest.approx(np.linalg.norm(actual - initial))
        assert telemetry["weight_norms_initial_and_epochs"][0][name] == pytest.approx(np.linalg.norm(initial))
        assert telemetry["weight_norms_initial_and_epochs"][-1][name] == pytest.approx(np.linalg.norm(actual))
    assert telemetry["train_unique_predicted_roles"] == 4
    assert telemetry["bptt"] is False
    assert before == [getattr(vectors, name).tobytes() for name in names]
    with pytest.raises(RuntimeError, match="frozen"):
        trained.fit(transitions)


def test_fixed_shapes_normalization_and_special_codes(vectors, vocabulary, lexical):
    shapes = {"W_E": (32, 96), "P_l": (32, 96), "P_A": (128, 41),
              "P_B": (128, 73), "P_C": (128, 105), "W_A": (32, 256)}
    for name, shape in shapes.items():
        matrix = getattr(vectors, name)
        assert matrix.shape == shape
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=0), 1)
        assert not matrix.flags.writeable
    assert vectors.e_r.shape == (10, 32)
    assert vectors.e_c.shape == (257, 32)
    assert vocabulary.words[:4] == ("UNK", "PUNCT", "EOS", "BOUNDARY")
    assert vocabulary.concept(lexical["The"]) == NONE
    assert vocabulary.concept(Token("unseen", "unseen", "NOUN")) == OTHER
    assert len(vocabulary.concepts) == 256
    assert vectors.phi("START", lexical["She"], vocabulary.concept(lexical["She"])).shape == (73,)


def test_roll_event_history_and_projection_formulas(vectors, lexical):
    np.testing.assert_array_equal(roll_left(np.arange(32)), np.r_[np.arange(1, 32), 0])
    for k in range(32):
        np.testing.assert_array_equal(roll_left(np.arange(32), k), (np.arange(32) + k) % 32)
    state = State(vectors)
    for word in ("man", "dog", "bit"):
        previous = state.h.copy()
        update = state.advance(lexical[word])
        event = vectors.event(lexical[word], update["event_role"], state.vocabulary.concept(lexical[word]))
        np.testing.assert_allclose(state.h, norm(0.8 * roll_left(previous) + 0.2 * event))
        np.testing.assert_allclose(state.l[-1], event)
    role = np.eye(9)[STATE_ROLES.index(state.r)]
    local = norm(vectors.P_l @ state.l.ravel())
    np.testing.assert_allclose(state.key("A"), norm(vectors.P_A @ np.r_[role, local]))
    np.testing.assert_allclose(state.key("B"), norm(vectors.P_B @ np.r_[role, state.h, local]))
    np.testing.assert_allclose(state.key("C"), norm(vectors.P_C @ np.r_[role, state.h, norm(vectors.W_A @ state.a), local]))
    np.testing.assert_array_equal(norm(np.zeros(32)), np.zeros(32))


def test_gate_table_and_noise_control(vectors, lexical):
    assert GATES.shape == (9, 8)
    np.testing.assert_array_equal(GATES[:, -2:], 0)
    np.testing.assert_array_equal(GATES[-1], 0)
    state = State(vectors)
    dog = lexical["dog"]
    concept = state.vocabulary.concept(dog)
    state.r = "NEG"
    assert not state.advance(dog)["depleted"]
    assert state.a[concept] == 1
    state = State(vectors)
    update = state.advance(dog, predicted_concept=OTHER)
    assert not update["depleted"] and not update["significant"]
    np.testing.assert_array_equal(state.h, np.zeros(32))
    np.testing.assert_array_equal(state.a, np.ones(256))
    state = State(vectors)
    state.advance(lexical["She"])
    previous = state.h.copy()
    local = state.l.copy()
    assert not state.advance(lexical["however"])["significant"]
    np.testing.assert_allclose(state.h, norm(roll_left(previous)))
    np.testing.assert_array_equal(state.l, local)
    state = State(vectors, stop_enabled=False)
    assert state.advance(lexical["however"])["significant"]


def test_memory_preserves_duplicates_eos_and_stable_ties(vectors, lexical):
    doc = [Token("dog", "dog", "NOUN", role="SUBJ"), Token("barked", "bark", "VERB", role="PRED")]
    memory = Memory.build([doc, doc], vectors, ManualAutomaton(), lambda s: s.key("A"))
    assert memory.telemetry()["N_mem"] == 6
    assert sum(r.boundary == "EOS" for r in memory.records) == 2
    assert memory.records[0] == memory.records[3]
    assert not memory.keys.flags.writeable
    keys = np.tile(np.eye(128)[0], (40, 1))
    record = Record(lexical["dog"], "SUBJ", vectors.vocabulary.concept(lexical["dog"]), "NONE")
    memory = Memory(keys, [record] * 40)
    retrieval = memory.retrieve(keys[0])
    np.testing.assert_array_equal(retrieval.indices, np.arange(32))
    assert retrieval.scores[0]["dog"] == pytest.approx(32 * np.exp(10))


def test_invalid_eos_is_counted_and_cannot_escape_filter(vectors):
    eos = Token("EOS", "EOS", "X", role="EOS")
    memory = Memory([np.eye(128)[0]], [Record(eos, "EOS", NONE, "EOS")])
    decoder = Decoder(memory, vectors, ManualAutomaton(), lambda s: s.key("A"), "C")
    result = decoder.run([], mode="autonomous")
    assert result["predictions"][0][0] is None
    assert result["counters"]["invalid_eos_attempt"] == 1
    assert result["counters"]["missing_eos"] == 1


def test_depletion_filter_requires_gate_and_logs_empty_fallback(vectors, lexical):
    dog = lexical["dog"]
    concept = vectors.vocabulary.concept(dog)
    memory = Memory([np.eye(128)[0]], [Record(dog, "OBJ", concept, "NONE")])
    decoder = Decoder(memory, vectors, ManualAutomaton(), lambda s: s.key("C"), "C")
    state = State(vectors)
    state.a[concept] = 0
    state.r = "PRED"
    counters = dict(a_empty_fallback=0, invalid_eos_attempt=0)
    result = decoder.choose(state, memory.retrieve(state.key("C")), counters)
    assert result[0] == "dog" and counters["a_empty_fallback"] == 1
    state.r = "NEG"
    assert decoder.allowed_a(state, dog)
    decoder.choose(state, memory.retrieve(state.key("C")), counters)
    assert counters["a_empty_fallback"] == 1


def test_invalid_eos_does_not_mask_depletion_fallback(vectors, lexical):
    dog = lexical["dog"]
    concept = vectors.vocabulary.concept(dog)
    eos = Token("EOS", "EOS", "X", role="EOS")
    memory = Memory(np.tile(np.eye(128)[0], (2, 1)),
                    [Record(eos, "EOS", NONE, "EOS"), Record(dog, "OBJ", concept, "NONE")])
    decoder = Decoder(memory, vectors, ManualAutomaton(), lambda s: s.key("C"), "C")
    state = State(vectors)
    state.a[concept] = 0
    counters = dict(a_empty_fallback=0, invalid_eos_attempt=0)
    assert decoder.choose(state, memory.retrieve(state.key("C")), counters)[0] == "dog"
    assert counters == {"a_empty_fallback": 1, "invalid_eos_attempt": 1}


def test_teacher_forcing_uses_gold_words_but_voted_roles(vectors, lexical):
    observed = []

    class Spy(ManualAutomaton):
        def transition(self, role, token, concept=NONE):
            observed.append((role, token.text))
            return super().transition(role, token, concept)

    word = lexical["man"]
    memory = Memory([np.eye(128)[0]], [Record(word, "OBJ", vectors.vocabulary.concept(word), "NONE")])
    decoder = Decoder(memory, vectors, Spy(), lambda s: s.key("A"), "A")
    decoder.run([lexical["dog"], lexical["barked"]])
    assert observed == [("OBJ", "dog"), ("OBJ", "barked")]
    observed.clear()
    result = decoder.run([lexical["dog"]], mode="autonomous")
    assert result["steps"] == 32
    assert all(pair == ("OBJ", "man") for pair in observed)
    assert result["counters"]["missing_eos"] == 1


def test_valency_requires_verb_and_hard_length_limit(vectors):
    state = State(vectors)
    state.r, state.filled = "PRED", {"SUBJ"}
    assert not Valency().valid_eos(state)
    state.predicate, state.length = "sleep", 32
    assert Valency().valid_eos(state)
    state.length = 33
    assert not Valency().valid_eos(state)
    state.predicate, state.length, state.r = "see", 2, "BOUNDARY"
    assert not Valency().valid_eos(state)
    state.filled.add("OBJ")
    assert Valency().valid_eos(state)


def test_collision_thresholds_and_seed_bootstrap():
    thresholds = calibrate_collisions(np.linspace(0, 1, 200), np.linspace(-1, 0, 200))
    assert thresholds["tau_eq"] == pytest.approx(0.05)
    assert thresholds["tau_diff"] == pytest.approx(-0.05)
    assert thresholds["separation_failed"] is True
    snapshot = dict(thresholds)
    result = collision_metrics(np.full(200, thresholds["tau_eq"]), np.ones(200), thresholds)
    assert result == {"C_eq": 0.0, "C_diff": 1.0}
    assert thresholds == snapshot
    seeds = {seed: {"accuracy": value} for seed, value in zip((42, 43, 44), (0.0, 0.5, 1.0))}
    first = aggregate_seeds(seeds)
    assert first == aggregate_seeds(seeds)
    assert first["bootstrap_n"] == 10000 and first["bootstrap_seed"] == 2025
    assert first["metrics"]["accuracy"]["std"] == pytest.approx(0.5)
    row = ("dog", "SUBJ", 1, "NONE")
    assert retrieval_metrics([[row]], [[row, row]])["Acc_joint"] == 0.5


def test_legacy_key_matches_original_formula(vectors, lexical):
    import torch
    import torch.nn.functional as functional
    legacy = LegacyPositionalKey(vectors)
    state = State(vectors)
    for word in ("She", "gave", "him"):
        state.advance(lexical[word])
    v2, v1, current = [torch.from_numpy(legacy.words[vectors.vocabulary.word_id(t)].copy()) for t in state.surface_words]
    phase = torch.from_numpy(legacy.pos_phase_vecs[state.absolute_pos].copy())
    query = torch.from_numpy(legacy.q_vec.copy())
    roll = lambda v, k: torch.roll(v, k, 0)
    inputs = functional.normalize(torch.cat((roll(v1, 2) * roll(current, 1) * phase * query,
        roll(v2, 3) * roll(current, 1) * roll(query, 4), current * phase * roll(query, 2),
        roll(v1, 1) * phase * query)), dim=0)
    raw = torch.relu(inputs @ torch.from_numpy(legacy.w_basal_branch.copy()))
    values, indices = torch.topk(raw, 32)
    expected = torch.zeros_like(raw)
    expected.scatter_(0, indices, values * values)
    np.testing.assert_allclose(legacy(state), functional.normalize(expected, dim=0).numpy(), atol=1e-6)


@pytest.mark.parametrize("baseline", ["A", "B", "C"])
@pytest.mark.parametrize("mode", ["teacher_forcing", "autonomous"])
def test_boundary_eos_memory_regression(vectors, baseline, mode):
    document = [Token("She", "she", "PRON", role="SUBJ"),
                Token("sings", "sing", "VERB", role="PRED"),
                Token(".", ".", "PUNCT", role="BOUNDARY")]
    automaton = ManualAutomaton()
    key = lambda state: state.key(baseline)
    memory = Memory.build([document] * 32, vectors, automaton, key)
    assert sum(record.boundary == "EOS" for record in memory.records) == 32
    assert not np.array_equal(memory.keys[0], memory.keys[3])
    result = Decoder(memory, vectors, automaton, key, baseline).run(document, mode=mode)
    assert result["predictions"][-1] == ("EOS", "EOS", NONE, "EOS")
    assert result["trace"][-1]["state"] == "BOUNDARY"
    assert result["trace"][-1]["valid_eos"]
    assert result["counters"]["missing_eos"] / 1 < 0.15
    assert result["diagnostics"]["eos_emissions"] == 1


def test_eos_reset_occurs_after_emission_and_preserves_closing_punctuation(vectors, lexical):
    state = State(vectors)
    for word in ("She", "sings", "."):
        state.advance(lexical[word])
    state.advance(Token('"', '"', "PUNCT"))
    assert state.r == "BOUNDARY" and state.boundary_pending
    assert state.predicate == "sing" and "SUBJ" in state.filled
    assert Valency().valid_eos(state)
    state.advance(Token("EOS", "EOS", "X", role="EOS"))
    assert state.r == "START" and not state.boundary_pending
    np.testing.assert_array_equal(state.h, 0)
    np.testing.assert_array_equal(state.l, 0)
    np.testing.assert_array_equal(state.a, 1)
    assert not state.filled and state.predicate is None


def test_training_eos_input_retains_boundary(vocabulary):
    from ziwago.v1_spec.memory import training_transitions
    first = Token("She", "she", "PRON", role="SUBJ")
    verb = Token("sings", "sing", "VERB", role="PRED")
    stop = Token(".", ".", "PUNCT", role="BOUNDARY")
    transitions = training_transitions([[first, verb, stop, first, verb, stop]], vocabulary)
    assert transitions[3][0] == "START"
    assert transitions[-1][0] == "BOUNDARY"
    assert transitions[-1][1].text == "EOS"


def test_trained_transition_is_called_without_manual_fallback(vectors, lexical, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("T_manual must not execute in trained mode")
    monkeypatch.setattr(ManualAutomaton, "transition", forbidden)
    trained = TrainedAutomaton(vectors)
    document = [lexical["She"], lexical["sings"], lexical["."]]
    memory = Memory.build([document], vectors, trained, lambda state: state.key("B"))
    before = trained.transition_calls
    result = Decoder(memory, vectors, trained, lambda state: state.key("B"), "B").run(document)
    assert trained.transition_calls - before == len(document)
    assert result["diagnostics"]["transition_calls"] == len(document)


def test_h_and_a_have_causal_key_effect(vectors, lexical):
    state = State(vectors)
    for word in ("She", "gave", "book"):
        state.advance(lexical[word])
    a, b, c = (state.key(name) for name in ("A", "B", "C"))
    assert not np.array_equal(a, b) and not np.array_equal(b, c)
    history = state.h.copy()
    state.h[:] = 0
    np.testing.assert_array_equal(state.key("A"), a)
    assert not np.allclose(state.key("B"), b)
    assert not np.allclose(state.key("C"), c)
    state.h[:] = history
    state.a[:] = 1
    np.testing.assert_array_equal(state.key("A"), a)
    np.testing.assert_array_equal(state.key("B"), b)
    assert not np.allclose(state.key("C"), c)


def test_noise_and_trajectory_diagnostics_are_measured(vectors, lexical):
    word = lexical["dog"]
    memory = Memory([np.eye(128)[0]],
                    [Record(word, "SUBJ", vectors.vocabulary.concept(word), "NONE")])
    decoder = Decoder(memory, vectors, ManualAutomaton(), lambda state: state.key("C"), "C")
    clean = decoder.run([word, lexical["barked"]], p_noise=0)["diagnostics"]
    noisy = decoder.run([word, lexical["barked"]], p_noise=1)["diagnostics"]
    assert clean["noise_eligible"] == noisy["noise_eligible"] == 2
    assert clean["noise_applied"] == 0 and noisy["noise_applied"] == 2
    assert clean["key_ablation_h_changed"] > 0 and noisy["key_ablation_h_changed"] == 0
    assert clean["key_ablation_a_changed"] > 0 and noisy["key_ablation_a_changed"] == 0
    assert clean["significant_events"] == 2 and noisy["significant_events"] == 0


def test_sparse_legacy_memory_matches_dense_votes(vectors, lexical):
    legacy = LegacyPositionalKey(vectors)
    document = [lexical["She"], lexical["sings"], lexical["."]]
    sparse = Memory.build([document] * 12, vectors, ManualAutomaton(), legacy)
    keys = sparse.keys
    dense_keys = np.zeros(keys.shape)
    rows = np.repeat(np.arange(keys.shape[0]), np.diff(keys.indptr))
    dense_keys[rows, keys.indices] = keys.data
    dense = Memory(dense_keys, sparse.records)
    assert sparse.telemetry()["immutable"]
    assert sparse.telemetry()["memory_key_bytes"] == sum(
        array.nbytes for array in (keys.data, keys.indices, keys.indptr))
    assert sparse.telemetry()["memory_key_bytes"] < dense_keys.nbytes / 100
    assert all(not array.flags.writeable for array in (keys.data, keys.indices, keys.indptr))
    clone = Memory(keys, sparse.records)
    assert not np.shares_memory(clone.keys.data, keys.data)
    for query in dense_keys[:4]:
        left, right = sparse.retrieve(query), dense.retrieve(query)
        np.testing.assert_array_equal(left.indices, right.indices)
        np.testing.assert_allclose(left.similarities, right.similarities, atol=1e-14)
        assert left.prediction == right.prediction
        for actual, expected in zip(left.scores, right.scores):
            assert list(actual) == list(expected)
            for field in expected:
                assert actual[field] == pytest.approx(expected[field], rel=1e-12)


def test_sparse_reduction_handles_empty_rows():
    from ziwago.v1_spec.memory import _SparseKeys
    keys = _SparseKeys(np.array([2., -3.]), np.array([0, 2]),
                       np.array([0, 0, 1, 1, 2, 2]), (5, 4))
    np.testing.assert_array_equal(keys @ np.array([3., 9., 2., 1.]), [0, 6, 0, -6, 0])
    empty = _SparseKeys(np.zeros(0), np.zeros(0, dtype=int), np.zeros(4, dtype=int), (3, 4))
    np.testing.assert_array_equal(empty @ np.ones(4), 0)


def test_content_roles_exclude_control_states():
    assert CONTENT_ROLES == {"SUBJ", "PRED", "OBJ", "IOBJ", "MOD", "NEG"}


@pytest.mark.parametrize("role", ["SUBJ", "PRED", "OBJ", "IOBJ", "MOD", "NEG"])
@pytest.mark.parametrize("voted_concept", [NONE, OTHER])
def test_actual_content_fills_voted_role_despite_special_concept(vectors, lexical, role, voted_concept):
    state = State(vectors)
    dog = lexical["dog"]
    assert state.vocabulary.concept_type(state.vocabulary.concept(dog)) == "NOUN"
    update = state.advance(dog, predicted_role=role, predicted_concept=voted_concept)
    assert update["event_role"] == role
    assert state.filled == {role}
    assert not update["depleted"] and not update["significant"]
    np.testing.assert_array_equal(state.a, np.ones(256))
    np.testing.assert_array_equal(state.h, np.zeros(32))
    np.testing.assert_array_equal(state.l, np.zeros((3, 32)))


@pytest.mark.parametrize("old_role,gate,available", [("NEG", 0, 1), ("PRED", 1, 0), ("NEG", 0, 0)])
def test_actual_content_fills_role_without_gate_or_new_depletion(vectors, lexical, old_role, gate, available):
    state = State(vectors)
    concept = state.vocabulary.concept(lexical["dog"])
    state.r, state.filled = old_role, {"SUBJ"}
    state.a[concept] = available
    before = state.a.copy()
    assert state.vocabulary.gate(old_role, concept) == gate
    update = state.advance(lexical["dog"], predicted_role="OBJ", predicted_concept=concept)
    assert not update["depleted"]
    assert state.filled == {"SUBJ", "OBJ"}
    np.testing.assert_array_equal(state.a, before)


@pytest.mark.parametrize("role", ["SUBJ", "PRED", "OBJ", "IOBJ", "MOD", "NEG"])
@pytest.mark.parametrize("token,actual_type", [
    (Token("The", "the", "DET"), "NONE"),
    (Token("unseen", "unseen", "NOUN"), "OTHER"),
])
def test_special_actual_concept_cannot_fill_role_from_known_vote(vectors, lexical, role, token, actual_type):
    state = State(vectors)
    assert state.vocabulary.concept_type(state.vocabulary.concept(token)) == actual_type
    update = state.advance(token, predicted_role=role,
                           predicted_concept=state.vocabulary.concept(lexical["dog"]))
    assert update["event_role"] == role
    assert state.filled == set()


@pytest.mark.parametrize("role", ["START", "BOUNDARY", "EOS"])
def test_actual_content_cannot_fill_non_content_event_role(vectors, lexical, role):
    state = State(vectors)
    update = state.advance(lexical["dog"], predicted_role=role)
    assert update["event_role"] == role
    assert state.filled == set()


@pytest.mark.parametrize("filled,expected", [(set(), False), ({"SUBJ"}, False), ({"SUBJ", "OBJ"}, True)])
def test_valid_eos_depends_on_filled_roles_not_availability(vectors, filled, expected):
    state, valency = State(vectors), Valency()
    state.r, state.predicate, state.length, state.filled = "BOUNDARY", "see", 3, filled.copy()
    for availability in (np.ones(256), np.zeros(256), np.full(256, 0.5), np.arange(256) % 2):
        state.a[:] = availability
        assert valency.valid_eos(state) is expected
        assert state.filled == filled
        np.testing.assert_array_equal(state.a, availability)


@pytest.mark.parametrize("next_word,role,filled,length", [
    ("EOS", "EOS", set(), 0), ("He", "SUBJ", {"SUBJ"}, 1), ("The", "MOD", set(), 1),
])
def test_noisy_filled_roles_survive_punctuation_until_boundary_or_eos_reset(vectors, lexical, next_word, role, filled, length):
    state, valency = State(vectors), Valency()
    for word, voted_role, concept in (("She", "SUBJ", OTHER), ("saw", "PRED", NONE), ("book", "OBJ", OTHER)):
        state.advance(lexical[word], predicted_role=voted_role, predicted_concept=concept)
    for punctuation in (lexical["."], Token('"', '"', "PUNCT")):
        state.advance(punctuation, predicted_role="BOUNDARY", predicted_concept=NONE)
        assert state.boundary_pending and state.r == "BOUNDARY"
        assert state.filled == {"SUBJ", "PRED", "OBJ"}
        assert state.predicate == "see" and valency.valid_eos(state)
        np.testing.assert_array_equal(state.a, np.ones(256))
    token = Token("EOS", "EOS", "X", role="EOS") if next_word == "EOS" else lexical[next_word]
    state.advance(token, predicted_role=role, predicted_concept=NONE)
    assert state.filled == filled
    assert state.length == length and state.predicate is None
    assert not state.boundary_pending and not valency.valid_eos(state)
    if next_word == "EOS":
        assert state.r == "START"
    np.testing.assert_array_equal(state.a, np.ones(256))


@pytest.mark.parametrize("gamma", [0, 10.01, 15, 20.01, float("inf"), float("nan"), "20", None])
def test_memory_rejects_gamma_outside_fixed_comparison(lexical, gamma):
    memory = Memory([[1.0]], [Record(lexical["dog"], "SUBJ", 0, "NONE")])
    with pytest.raises(ValueError, match="gamma=10 or gamma=20"):
        memory.retrieve([1.0], gamma=gamma)
    assert not memory.neighbor_cache
    assert memory.neighbor_cache_hits == memory.neighbor_cache_misses == 0


def test_gamma20_reuses_exact_neighbors_but_recomputes_all_field_votes(vectors, lexical):
    dog, book = lexical["dog"], lexical["book"]
    first = Record(dog, "SUBJ", vectors.vocabulary.concept(dog), "NONE")
    second = Record(book, "OBJ", vectors.vocabulary.concept(book), "BOUNDARY")
    eos = Record(Token("EOS", "EOS", "X", role="EOS"), "EOS", NONE, "EOS")
    similarities = np.array([0.2] + [0.1] * 4 + [-0.9] * 35)
    memory = Memory(similarities[:, None], [first] + [second] * 4 + [eos] * 35)
    default = memory.retrieve([1.0])
    sharper = memory.retrieve([1.0], gamma=20.0)
    values = [(r.token.text, r.role, r.concept, r.boundary) for r in (first, second, eos)]
    for result, gamma in ((default, 10), (sharper, 20)):
        np.testing.assert_array_equal(result.indices, np.arange(32))
        np.testing.assert_array_equal(result.similarities, similarities[:32])
        weights = [np.exp(gamma * 0.2), 4 * np.exp(gamma * 0.1), 27 * np.exp(gamma * -0.9)]
        for field in range(4):
            assert result.scores[field] == pytest.approx({row[field]: w for row, w in zip(values, weights)})
    assert default.prediction == values[1]
    assert sharper.prediction == values[0]
    assert memory.neighbor_cache_misses == 1 and memory.neighbor_cache_hits == 1
    assert sharper.tokens is not default.tokens
    assert all(left is not right for left, right in zip(default.scores, sharper.scores))
    sharp_scores = tuple(dict(score) for score in sharper.scores)
    sharp_tokens = dict(sharper.tokens)
    sharper.scores[0].clear()
    sharper.tokens.clear()
    fresh = memory.retrieve([1.0], gamma=20.0)
    assert fresh.scores == sharp_scores and fresh.tokens == sharp_tokens
    assert fresh.prediction == values[0]
    repeated = memory.retrieve([1.0], gamma=10.0)
    assert repeated.scores == default.scores and repeated.tokens == default.tokens
    assert repeated.prediction == default.prediction
    assert memory.neighbor_cache_misses == 1 and memory.neighbor_cache_hits == 3


@pytest.mark.parametrize("gamma", [10.0, 20.0])
def test_gamma_vote_ties_use_earliest_memory_index_not_nearest_or_label_order(gamma):
    first = Record(Token("zeta", "zeta", "NOUN"), "SUBJ", 2, "NONE")
    second = Record(Token("alpha", "alpha", "NOUN"), "OBJ", 1, "BOUNDARY")
    memory = Memory([[0.1], [0.2], [0.2], [0.1]], [first, second, first, second])
    result = memory.retrieve([1.0], gamma=gamma)
    np.testing.assert_array_equal(result.indices, [1, 2, 0, 3])
    first_values = ("zeta", "SUBJ", 2, "NONE")
    second_values = ("alpha", "OBJ", 1, "BOUNDARY")
    assert result.prediction == first_values
    for field, (left, right) in enumerate(zip(first_values, second_values)):
        assert list(result.scores[field]) == [left, right]
        assert result.scores[field][left] == result.scores[field][right]
        assert result.scores[field][left] == pytest.approx(np.exp(gamma * 0.1) + np.exp(gamma * 0.2))


def test_idf_weights_rare_candidates_and_flips_votes(vectors, lexical):
    dog = lexical["dog"]
    dog_concept = vectors.vocabulary.concept(dog)
    eos = Token("EOS", "EOS", "X", role="EOS")
    records = [Record(dog, "SUBJ", dog_concept, "NONE")] * 8 + [Record(eos, "EOS", NONE, "EOS")] * 2
    # 8 frequent neighbors at similarity 0 (weight 1 each) vs 2 rare at ln(3.5)/10
    # (weight 3.5 each): plain totals 8 vs 7, so the frequent label wins without IDF.
    similarities = np.array([0.0] * 8 + [np.log(3.5) / 10] * 2)
    memory = Memory(similarities[:, None], records)
    w, r, c, b = memory.idf_tables()
    assert w["dog"] == pytest.approx(np.log(10 / 9))
    assert w["EOS"] == pytest.approx(np.log(10 / 3))
    assert r["SUBJ"] == pytest.approx(np.log(10 / 9))
    assert c[dog_concept] == pytest.approx(np.log(10 / 9))
    assert c[NONE] == pytest.approx(np.log(10 / 3))
    assert b["NONE"] == pytest.approx(np.log(10 / 9))
    assert b["EOS"] == pytest.approx(np.log(10 / 3))
    plain = memory.retrieve([1.0])
    weighted = memory.retrieve([1.0], use_idf=True)
    # IDF rescales votes only; neighbor selection is unchanged.
    np.testing.assert_array_equal(plain.indices, weighted.indices)
    np.testing.assert_array_equal(plain.similarities, weighted.similarities)
    assert plain.scores[0]["dog"] == pytest.approx(8.0)
    assert plain.scores[0]["EOS"] == pytest.approx(7.0)
    assert plain.prediction == ("dog", "SUBJ", dog_concept, "NONE")
    assert weighted.scores[3]["NONE"] == pytest.approx(8.0 * np.log(10 / 9))
    assert weighted.scores[3]["EOS"] == pytest.approx(7.0 * np.log(10 / 3))
    assert weighted.prediction == ("EOS", "EOS", NONE, "EOS")


def test_use_idf_false_reproduces_default_bit_for_bit(vectors, lexical):
    records = [Record(lexical["dog"], "SUBJ", vectors.vocabulary.concept(lexical["dog"]), "NONE"),
               Record(lexical["book"], "OBJ", vectors.vocabulary.concept(lexical["book"]), "BOUNDARY"),
               Record(Token("EOS", "EOS", "X", role="EOS"), "EOS", NONE, "EOS")]
    memory = Memory(np.array([[0.3], [0.2], [0.1]]), records)
    for gamma in (10.0, 20.0):
        default = memory.retrieve([1.0], gamma=gamma)
        explicit = memory.retrieve([1.0], gamma=gamma, use_idf=False)
        assert default.prediction == explicit.prediction
        np.testing.assert_array_equal(default.indices, explicit.indices)
        np.testing.assert_array_equal(default.similarities, explicit.similarities)
        for field in range(4):
            assert list(default.scores[field]) == list(explicit.scores[field])
            for value in default.scores[field]:
                assert default.scores[field][value] == explicit.scores[field][value]


def test_rare_verb_other_maps_to_verb_and_sets_predicate(vectors, lexical):
    # Regression guard: input_class is UPOS/lemma-based, never concept-based, so a
    # rare VERB landing in OTHER still routes as VERB and still sets the predicate.
    from ziwago.v1_spec.state import input_class
    rare = Token("respected", "respect", "VERB")
    assert vectors.vocabulary.concept(rare) == OTHER
    assert input_class(rare) == "VERB"
    assert input_class(rare, stop_enabled=False) == "VERB"
    manual = ManualAutomaton()
    known = vectors.vocabulary.concept(lexical["dog"])
    assert manual.transition("START", rare, OTHER) == manual.transition("START", rare, known)
    state = State(vectors)
    update = state.advance(rare)
    assert state.predicate == "respect"
    assert not update["significant"]


def test_neighbor_cache_uses_exact_query_bytes_and_read_only_arrays(lexical):
    memory = Memory([[1, 0], [0, 1], [-1, 0]], [Record(lexical["dog"], "SUBJ", 0, "NONE")] * 3)
    query = np.ones(2)
    signature = query.tobytes()
    original = memory.retrieve(query)
    copied_query = memory.retrieve(query.copy(), gamma=20)
    assert list(memory.neighbor_cache) == [signature]
    assert copied_query.indices is original.indices
    assert copied_query.similarities is original.similarities
    assert memory.neighbor_cache_hits == memory.neighbor_cache_misses == 1
    for array in (original.indices, original.similarities):
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0
    query[1] = np.nextafter(query[1], 2.0)
    changed = memory.retrieve(query)
    assert query.tobytes() != signature
    assert len(memory.neighbor_cache) == 2
    assert memory.neighbor_cache_misses == 2
    np.testing.assert_array_equal(original.indices, [0, 1, 2])
    np.testing.assert_array_equal(original.similarities, [1, 1, -1])
    np.testing.assert_array_equal(changed.indices, [1, 0, 2])
    np.testing.assert_array_equal(changed.similarities, [query[1], 1, -1])
    again = memory.retrieve(np.ones(2))
    np.testing.assert_array_equal(again.similarities, original.similarities)
    assert memory.telemetry()["neighbor_cache_hits"] == 2
    assert memory.telemetry()["neighbor_cache_misses"] == 2


def test_neighbor_cache_capacity_lru_eviction_preserves_exact_retrieval(lexical):
    memory = Memory(np.arange(80).reshape(40, 2) / 80,
                    [Record(lexical["dog"], "SUBJ", 0, "NONE")] * 40)
    queries = [np.array([1.0, i / 256]) for i in range(257)]
    first = memory.retrieve(queries[0])
    evicted = memory.retrieve(queries[1])
    for query in queries[2:256]:
        memory.retrieve(query)
    assert memory.neighbor_cache_capacity == len(memory.neighbor_cache) == 256
    assert memory.neighbor_cache_misses == 256 and memory.neighbor_cache_hits == 0
    np.testing.assert_array_equal(memory.retrieve(queries[0]).similarities, first.similarities)
    memory.retrieve(queries[256])
    assert len(memory.neighbor_cache) == 256
    assert queries[0].tobytes() in memory.neighbor_cache
    assert queries[1].tobytes() not in memory.neighbor_cache
    recomputed = memory.retrieve(queries[1])
    assert len(memory.neighbor_cache) == 256
    assert queries[2].tobytes() not in memory.neighbor_cache
    assert memory.neighbor_cache_misses == 258 and memory.neighbor_cache_hits == 1
    np.testing.assert_array_equal(recomputed.indices, evicted.indices)
    np.testing.assert_array_equal(recomputed.similarities, evicted.similarities)
    assert recomputed.indices is not evicted.indices
    assert recomputed.similarities is not evicted.similarities
    assert recomputed.scores == evicted.scores
    assert recomputed.prediction == evicted.prediction and recomputed.tokens == evicted.tokens


def test_memory_telemetry_counts_all_concepts_boundaries_and_eos(vectors, lexical):
    known = [Token(lemma, lemma, upos, role="MOD") for lemma, upos in vectors.vocabulary.concepts[:12]]
    unknown = Token("unseen", "unseen", "NOUN", role="SUBJ")
    assert vectors.vocabulary.concept(unknown) == OTHER
    documents = [[known[0], known[0], lexical["."], unknown, lexical["The"]],
                 [unknown, *known, lexical["The"]]]
    memory = Memory.build(documents, vectors, ManualAutomaton(), lambda state: state.key("A"))
    telemetry = memory.telemetry()
    assert telemetry["N_mem"] == 21
    assert telemetry["tokens"] == 19 and telemetry["clauses"] == 2
    assert telemetry["EOS_share"] == 2 / 21
    counts = {str(NONE): 5, str(OTHER): 2, "0": 3, **{str(i): 1 for i in range(1, 12)}}
    top = [(NONE, 5), (0, 3), (OTHER, 2), *[(i, 1) for i in range(1, 8)]]
    labels = {NONE: "NONE", OTHER: "OTHER", **dict(enumerate(vectors.vocabulary.concepts[:12]))}
    assert telemetry["concept_distribution"] == {
        "denominator": 21, "counts": counts, "OTHER_share": 2 / 21, "NONE_share": 5 / 21,
        "top10": [{"id": concept, "concept": labels[concept], "count": count, "share": count / 21}
                  for concept, count in top],
    }
    assert telemetry["boundary_distribution"] == {
        "EOS": {"count": 2, "share": 2 / 21}, "BOUNDARY": {"count": 1, "share": 1 / 21},
        "NONE": {"count": 18, "share": 18 / 21},
    }


def test_memory_telemetry_retains_zero_boundary_categories_for_eos_only():
    eos = Token("EOS", "EOS", "X", role="EOS")
    telemetry = Memory([[1.0]], [Record(eos, "EOS", NONE, "EOS")]).telemetry()
    assert telemetry["N_mem"] == telemetry["clauses"] == 1
    assert telemetry["tokens"] == 0
    assert telemetry["concept_distribution"] == {
        "denominator": 1, "counts": {str(NONE): 1}, "OTHER_share": 0.0, "NONE_share": 1.0,
        "top10": [{"id": NONE, "concept": "NONE", "count": 1, "share": 1.0}],
    }
    assert telemetry["boundary_distribution"] == {
        "EOS": {"count": 1, "share": 1.0}, "BOUNDARY": {"count": 0, "share": 0.0},
        "NONE": {"count": 0, "share": 0.0},
    }


def test_decoder_topk_diagnostics_follow_neighbor_records_not_rank(vectors, lexical):
    records = []
    for concept in (7, 4, 1, 2):
        lemma, upos = vectors.vocabulary.concepts[concept]
        records.append(Record(Token(lemma, lemma, upos), "SUBJ", concept, "NONE"))
    memory = Memory([[0.1], [0.3], [0.2], [-0.1]], records)
    decoder = Decoder(memory, vectors, ManualAutomaton(), lambda state: np.ones(1), "A")
    result = decoder.run([lexical["She"]], diagnostic_topk=True)
    assert [row["position"] for row in result["trace"]] == [0, 1]
    assert result["gold"][1] == ("EOS", "EOS", NONE, "EOS")
    for row in result["trace"]:
        assert row["topk_concepts"] == [4, 1, 7, 2]
        assert row["b_vote"] == "NONE"


@pytest.fixture
def preflight_stub():
    def make(traces):
        calls = []

        def run(document, **kwargs):
            index = len(calls)
            calls.append((document, kwargs))
            return {"trace": traces[index]}

        return SimpleNamespace(gamma=10.0, run=run, calls=calls)
    return make


def test_memory_preflight_samples_first_100_trace_rows_at_their_gold_positions(preflight_stub):
    from scripts.run_v1_spec_baseline import memory_preflight
    documents = [[Token(f"d{index}p{position}", f"d{index}p{position}", "NOUN")
                  for position in range(length)] for index, length in enumerate((5, 110, 1))]
    gold = [[(token.text, token.role, index * 110 + position, "NONE")
             for position, token in enumerate(document)] + [("EOS", "EOS", NONE, "EOS")]
            for index, document in enumerate(documents)]
    selections = [{"source_sentence_index0": index} for index in (101, 909, 2001)]
    # Sparse trace positions deliberately differ from enumerate(trace), including an EOS row.
    traces = [[{"position": 2, "topk_concepts": [2] + [OTHER] * 31, "valid_eos": False, "b_vote": "EOS"},
               {"position": 5, "topk_concepts": [NONE] * 32, "valid_eos": True, "b_vote": "EOS"}],
              [{"position": position, "topk_concepts": [110 + position] + [OTHER] * 16 + [NONE] * 15,
                "valid_eos": index % 2 == 0, "b_vote": ("EOS", "BOUNDARY", "NONE")[index % 3]}
               for index, position in enumerate(range(3, 107))], []]
    decoder = preflight_stub(traces)
    result = memory_preflight(decoder, documents, gold, 43, selections)
    assert result["queries"] == 100 and result["neighbors"] == 3200
    assert result["gold_in_topk"] == 1.0 and result["gold_in_topk_hits"] == 100
    assert result["other_none_frac"] == 3101 / 3200 and result["other_none_neighbors"] == 3101
    assert result["gamma20_trigger"] is True
    assert result["gamma"] == decoder.gamma
    assert (result["mode"], result["p_noise"], result["split"]) == ("teacher_forcing", 0, "dev")
    assert result["b_votes_when_valid_eos"] == {"EOS": 18, "BOUNDARY": 16, "NONE": 16}
    assert result["valid_eos_queries"] == 50
    raw = result["raw_queries"]
    assert len(raw) == 100 and all(row["gold_in_topk"] for row in raw)
    assert raw[:2] == [
        {"source_sentence_index0": 101, "position": 2, "gold": gold[0][2], "gold_concept": 2,
         "gold_in_topk": True, "topk_concepts": [2] + [OTHER] * 31, "valid_eos": False, "b_vote": "EOS"},
        {"source_sentence_index0": 101, "position": 5, "gold": gold[0][5], "gold_concept": NONE,
         "gold_in_topk": True, "topk_concepts": [NONE] * 32, "valid_eos": True, "b_vote": "EOS"},
    ]
    assert [row["source_sentence_index0"] for row in raw[2:]] == [909] * 98
    assert [row["position"] for row in raw[2:]] == list(range(3, 101))
    assert [row["gold_concept"] for row in raw[2:]] == list(range(113, 211))
    assert [row["topk_concepts"] for row in raw[2:]] == [[concept] + [OTHER] * 16 + [NONE] * 15 for concept in range(113, 211)]
    assert result["b_vote_shares_when_valid_eos"] == {"EOS": 18 / 50, "BOUNDARY": 16 / 50, "NONE": 16 / 50}
    assert result["zero_denominator"] is False
    assert len(decoder.calls) == 2
    for index, (document, kwargs) in enumerate(decoder.calls):
        assert document is documents[index]
        assert kwargs == {
            "mode": "teacher_forcing", "p_noise": 0,
            "seed": int(np.random.SeedSequence([43, 1, index]).generate_state(1)[0]),
            "oracle_boundary": True, "diagnostic_topk": True,
        }


@pytest.mark.parametrize("hits,special_neighbors,trigger", [
    (70, 1601, False), (71, 1600, False), (70, 1600, False),
    (71, 1601, True), (69, 1601, False), (71, 1599, False),
])
def test_memory_preflight_gamma20_requires_both_strict_thresholds(preflight_stub, hits, special_neighbors, trigger):
    from scripts.run_v1_spec_baseline import memory_preflight
    document = [Token("gold", "gold", "NOUN", role="SUBJ")] * 100
    gold = [[("gold", "SUBJ", 7, "NONE")] * 100 + [("EOS", "EOS", NONE, "EOS")]]
    trace = []
    for position in range(100):
        concepts = [7 if position < hits else 8]
        for neighbor in range(31):
            offset = position * 31 + neighbor
            concepts.append((NONE if offset % 2 == 0 else OTHER) if offset < special_neighbors else 8)
        trace.append({"position": position, "topk_concepts": concepts, "valid_eos": False, "b_vote": "EOS"})
    result = memory_preflight(preflight_stub([trace]), [document], gold, 42,
                              [{"source_sentence_index0": 17}])
    assert result["queries"] == 100 and result["neighbors"] == 3200
    assert result["gold_in_topk"] == hits / 100
    assert result["other_none_frac"] == special_neighbors / 3200
    assert result["gamma20_trigger"] is trigger
    assert sum(row["gold_in_topk"] for row in result["raw_queries"]) == hits
    assert result["b_votes_when_valid_eos"] == {"EOS": 0, "BOUNDARY": 0, "NONE": 0}
    assert result["valid_eos_queries"] == 0 and result["zero_denominator"] is True
    assert result["b_vote_shares_when_valid_eos"] == {"EOS": 0, "BOUNDARY": 0, "NONE": 0}


@pytest.mark.parametrize("trace_lengths", [(50, 49), (0, 0)])
def test_memory_preflight_rejects_fewer_than_100_actual_trace_rows(preflight_stub, trace_lengths):
    from scripts.run_v1_spec_baseline import memory_preflight
    documents = [[Token("the", "the", "DET")] * 200 for _ in trace_lengths]
    gold = [[("the", "MOD", NONE, "NONE")] * 200 + [("EOS", "EOS", NONE, "EOS")]
            for _ in trace_lengths]
    traces = [[{"position": position, "topk_concepts": [NONE] * 32, "valid_eos": False, "b_vote": "NONE"}
               for position in range(length)] for length in trace_lengths]
    decoder = preflight_stub(traces)
    with pytest.raises(ValueError, match="at least 100 actual validation queries"):
        memory_preflight(decoder, documents, gold, 42,
                         [{"source_sentence_index0": index} for index in range(len(documents))])
    assert len(decoder.calls) == len(documents)


@pytest.mark.parametrize("failed_field", [None, "Acc_w", "Acc_r", "Acc_c", "Acc_b", "all"])
@pytest.mark.parametrize("joint_pass", [False, True])
@pytest.mark.parametrize("separation_failed", [False, True])
def test_checkpoint_criterion_fields_or_joint_requires_separation(failed_field, joint_pass, separation_failed):
    from scripts.run_v1_spec_baseline import checkpoint_criterion
    metrics = {"Acc_w": 0.35, "Acc_r": 0.55, "Acc_c": 0.30, "Acc_b": 0.80}
    for name in metrics:
        if failed_field in (name, "all"):
            metrics[name] = np.nextafter(metrics[name], 0.0)
    metrics["Acc_joint"] = 0.08 if joint_pass else np.nextafter(0.08, 0.0)
    expected = not separation_failed and (failed_field is None or joint_pass)
    assert checkpoint_criterion(metrics, {"separation_failed": separation_failed}) is expected


@pytest.mark.parametrize("neighbors", [0, 1, 31, 33])
def test_memory_preflight_rejects_noncanonical_neighbor_count(preflight_stub, neighbors):
    from scripts.run_v1_spec_baseline import memory_preflight
    trace = [{"position": 0, "topk_concepts": [NONE] * neighbors, "valid_eos": False, "b_vote": "NONE"}]
    with pytest.raises(ValueError, match="exactly 32 actual neighbors"):
        memory_preflight(preflight_stub([trace]), [[Token("a", "a", "DET")]],
                         [[("a", "MOD", NONE, "NONE")]], 42, [{"source_sentence_index0": 0}])


def test_runner_csv_keeps_gammas_separate_and_all_requested_fields(tmp_path):
    from scripts.run_v1_spec_baseline import summarize, save_csv, save_table, TABLE_METRICS
    records = []
    for gamma in (10.0, 20.0):
        for baseline in ("A", "B", "C", "pos_idx"):
            for seed in (42, 43, 44):
                records.append(dict(seed=seed, automaton="manual", baseline=baseline, p_noise=0.0,
                                    mode="teacher_forcing", gamma=gamma,
                                    metrics={k: (seed - 42) / 10 for k in TABLE_METRICS if k.startswith(("Acc_", "C_"))},
                                    counters={"premature_eos": seed - 42, "invalid_eos_attempt": 2},
                                    rates={"missing_eos_rate": 0.5, "a_empty_fallback_rate": 0.0},
                                    thresholds={"separation_failed": False},
                                    a_empty_fallback_limit_ok=True, missing_eos_acceptance_ok=False))
    summaries = summarize(records)
    assert len(summaries) == 8
    for summary in summaries:
        statistics = summary["statistics"]
        assert statistics["bootstrap_n"] == 10000 and statistics["bootstrap_seed"] == 2025
        assert statistics["metrics"]["Acc_w"]["std"] == pytest.approx(0.1)
        assert summary["paired_delta"]["metrics"]["delta_Acc_joint_vs_pos_idx"]["mean"] == 0
    report = {"aggregates": [s for s in summaries if s["gamma"] == 10],
              "gamma20_aggregates": [s for s in summaries if s["gamma"] == 20],
              "validation_aggregates": [], "training_aggregates": []}
    save_csv(tmp_path / "stats.csv", report)
    save_table(tmp_path / "table.csv", report)
    with (tmp_path / "table.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8 and set(TABLE_METRICS).issubset(rows[0])
    assert [float(row["gamma"]) for row in rows] == [10.0, 20.0] * 4
    assert all("+/-" in row[k] and "[" in row[k] for row in rows for k in TABLE_METRICS)
    with (tmp_path / "stats.csv").open(encoding="utf-8") as stream:
        raw = list(csv.DictReader(stream))
    assert {row["scope"] for row in raw} == {"test", "test_gamma20"}
    assert all({"seed42", "seed43", "seed44", "ci95_low", "ci95_high"}.issubset(row) for row in raw)


class _ScriptedMemory:
    def __init__(self, steps):
        self.steps, self.calls = steps, 0

    def retrieve(self, key, gamma=10.0, use_idf=False):
        from ziwago.v1_spec.memory import Retrieval
        word, role, concept, boundary, token = self.steps[min(self.calls, len(self.steps) - 1)]
        self.calls += 1
        return Retrieval(np.zeros(1, dtype=int), np.zeros(1), ({word: 1.0}, {}, {}, {}),
                         (word, role, concept, boundary), {word: token})


def test_predicted_boundary_on_punctuation_keeps_state_for_eos(vectors, lexical):
    eos = Token("EOS", "EOS", "X", role="EOS")
    she = Token("She", "she", "PRON", role="SUBJ")
    sings = Token("sings", "sing", "VERB", role="PRED")
    stop = Token(".", ".", "PUNCT", role="BOUNDARY")
    steps = [("She", "SUBJ", vectors.vocabulary.concept(she), "NONE", she),
             ("sings", "PRED", vectors.vocabulary.concept(sings), "NONE", sings),
             (".", "BOUNDARY", NONE, "BOUNDARY", stop),
             ("EOS", "EOS", NONE, "EOS", eos)]
    decoder = Decoder(_ScriptedMemory(steps), vectors, ManualAutomaton(), lambda s: s.key("A"), "A")
    result = decoder.run([she, sings, stop], mode="autonomous", oracle_boundary=False)
    assert result["trace"][2]["predicate"] == "sing"
    assert {"SUBJ", "PRED"}.issubset(result["trace"][2]["filled"])
    assert result["trace"][3]["predicate"] == "sing" and result["trace"][3]["valid_eos"]
    assert result["predictions"][-1] == ("EOS", "EOS", NONE, "EOS")
    assert result["counters"]["missing_eos"] == 0 and result["counters"]["premature_eos"] == 0
    assert result["diagnostics"]["eos_emissions"] == 1


def test_predicted_boundary_before_content_token_starts_new_clause(vectors, lexical):
    eos = Token("EOS", "EOS", "X", role="EOS")
    steps = [("She", "SUBJ", vectors.vocabulary.concept(lexical["She"]), "NONE", lexical["She"]),
             ("sings", "PRED", vectors.vocabulary.concept(lexical["sings"]), "NONE", lexical["sings"]),
             ("The", "MOD", NONE, "BOUNDARY", lexical["The"]),
             ("EOS", "EOS", NONE, "EOS", eos)]
    decoder = Decoder(_ScriptedMemory(steps), vectors, ManualAutomaton(), lambda s: s.key("A"), "A")
    result = decoder.run([lexical["She"], lexical["sings"], lexical["The"]],
                         mode="autonomous", oracle_boundary=False)
    assert result["trace"][3]["predicate"] is None and result["trace"][3]["filled"] == []
    assert not result["trace"][3]["valid_eos"]
    assert result["counters"]["missing_eos"] == 1


def test_retrieval_metrics_publish_raw_counts_and_denominators():
    row, other = ("dog", "SUBJ", 1, "NONE"), ("cat", "OBJ", 2, "NONE")
    short = retrieval_metrics([[row, other]], [[row]])
    assert short["micro_denominator"] == 2 and short["macro_denominator"] == 1
    assert short["correct_w"] == 1 and short["correct_joint"] == 1 and short["Acc_w"] == 0.5
    long = retrieval_metrics([[row]], [[row, row]])
    assert long["micro_denominator"] == 2 and long["correct_w"] == 1 and long["Acc_joint"] == 0.5


def test_frozen_fingerprint_covers_grammar_assets(vectors, lexical):
    from scripts.run_v1_spec_baseline import frozen_fingerprint
    memory = Memory([np.eye(128)[0]], [Record(lexical["dog"], "SUBJ", 0, "NONE")])
    decoder = Decoder(memory, vectors, ManualAutomaton(), lambda s: s.key("A"), "A")
    before = frozen_fingerprint(decoder)
    assert before["training_updates"] == 0
    required = decoder.valency.fallback["required"]
    decoder.valency.fallback["required"] = ["SUBJ", "OBJ"]
    assert frozen_fingerprint(decoder)["arrays_sha256"] != before["arrays_sha256"]
    decoder.valency.fallback["required"] = required
    original = decoder.automaton.table["START", "NP"]
    decoder.automaton.table["START", "NP"] = "OBJ"
    assert frozen_fingerprint(decoder)["arrays_sha256"] != before["arrays_sha256"]
    decoder.automaton.table["START", "NP"] = original
    assert frozen_fingerprint(decoder) == before


def test_no_organism_imports():
    import sys
    assert not any(name.startswith("ziwago.organism") or name == "ziwago_assistant" for name in sys.modules)


def test_eos_gate_log_penalty_flips_votes_but_stays_soft(vectors, lexical):
    dog = lexical["dog"]
    eos = Token("EOS", "EOS", "X", role="EOS")
    records = [Record(dog, "SUBJ", vectors.vocabulary.concept(dog), "NONE"),
               Record(eos, "EOS", NONE, "EOS")]
    decoder = Decoder(Memory(np.array([[0.2], [0.25]]), records), vectors, ManualAutomaton(),
                      lambda s: np.ones(1), "A", use_eos_gate=True)
    retrieval = decoder.memory.retrieve(np.ones(1))
    assert retrieval.prediction[0] == "EOS" and retrieval.prediction[3] == "EOS"
    gated = decoder._penalize_eos(retrieval, 1.0)
    assert gated.scores[0]["EOS"] == pytest.approx(np.exp(2.5) * np.exp(-3.0))
    assert gated.scores[3]["EOS"] == pytest.approx(np.exp(2.5) * np.exp(-3.0))
    assert gated.prediction[0] == "dog" and gated.prediction[3] == "NONE"
    assert gated.prediction[1] == retrieval.prediction[1]
    assert gated.prediction[2] == retrieval.prediction[2]
    np.testing.assert_array_equal(gated.indices, retrieval.indices)
    np.testing.assert_array_equal(gated.similarities, retrieval.similarities)
    strong = Decoder(Memory(np.array([[0.2], [0.6]]), records), vectors, ManualAutomaton(),
                     lambda s: np.ones(1), "A", use_eos_gate=True)
    assert strong._penalize_eos(strong.memory.retrieve(np.ones(1)), 1.0).prediction[0] == "EOS"


def test_eos_gate_fraction_is_coverage_proportional(vectors):
    eos = Token("EOS", "EOS", "X", role="EOS")
    decoder = Decoder(Memory([[1.0]], [Record(eos, "EOS", NONE, "EOS")]), vectors,
                      ManualAutomaton(), lambda s: np.ones(1), "A", use_eos_gate=True)
    state = State(vectors)
    assert decoder._gate_fraction(state) == 1.0
    state.predicate = "give"
    state.filled = set()
    assert decoder._gate_fraction(state) == 1.0
    state.filled = {"SUBJ"}
    assert decoder._gate_fraction(state) == 0.5
    state.filled = {"SUBJ", "OBJ"}
    assert decoder._gate_fraction(state) == 0.0
    state.predicate = "unknown_verb"
    state.filled = set()
    assert decoder._gate_fraction(state) == 1.0
    state.filled = {"SUBJ"}
    assert decoder._gate_fraction(state) == 0.0
    retrieval = decoder.memory.retrieve(np.ones(1))
    half = decoder._penalize_eos(retrieval, 0.5)
    assert half.scores[0]["EOS"] == pytest.approx(np.exp(10.0) * np.exp(-1.5))
    assert half.prediction[0] == "EOS"


def test_eos_gate_off_keeps_outputs_and_diagnostics_identical(vectors, lexical):
    dog = lexical["dog"]
    eos = Token("EOS", "EOS", "X", role="EOS")
    records = [Record(dog, "SUBJ", vectors.vocabulary.concept(dog), "NONE"),
               Record(eos, "EOS", NONE, "EOS")]
    memory = Memory(np.array([[0.2], [0.25]]), records)
    document = [lexical["She"], lexical["sings"], lexical["."]]
    off = Decoder(memory, vectors, ManualAutomaton(), lambda s: np.ones(1), "A")
    explicit = Decoder(memory, vectors, ManualAutomaton(), lambda s: np.ones(1), "A",
                       use_eos_gate=False)
    r_off, r_explicit = off.run(document), explicit.run(document)
    assert r_off["predictions"] == r_explicit["predictions"]
    assert r_off["diagnostics"] == r_explicit["diagnostics"]
    assert r_off["counters"] == r_explicit["counters"]
    assert not any(k.startswith("eos_gate_") for k in r_off["diagnostics"])
    assert all("eos_gate_frac" not in row for row in r_off["trace"])
    on = Decoder(memory, vectors, ManualAutomaton(), lambda s: np.ones(1), "A", use_eos_gate=True)
    r_on = on.run(document)
    assert {"eos_gate_penalized_steps", "eos_gate_flip_w", "eos_gate_flip_b"}.issubset(r_on["diagnostics"])
    assert r_on["diagnostics"]["eos_gate_penalized_steps"] >= 1
    assert r_on["diagnostics"]["eos_gate_flip_w"] >= 1
    assert r_on["diagnostics"]["eos_gate_flip_b"] >= 1
    assert r_on["trace"][0]["eos_gate_frac"] == 1.0
    assert r_off["predictions"][0][3] == "EOS"
    assert r_on["predictions"][0][3] == "NONE"


def test_eos_gate_preserves_tie_break_order(vectors, lexical):
    records = [Record(lexical["dog"], "SUBJ", 0, "NONE"),
               Record(lexical["book"], "OBJ", 1, "NONE"),
               Record(Token("EOS", "EOS", "X", role="EOS"), "EOS", NONE, "EOS")]
    memory = Memory(np.array([[0.2], [0.2], [0.25]]), records)
    decoder = Decoder(memory, vectors, ManualAutomaton(), lambda s: np.ones(1), "A", use_eos_gate=True)
    retrieval = memory.retrieve(np.ones(1))
    assert list(retrieval.scores[0]) == ["EOS", "dog", "book"]
    gated = decoder._penalize_eos(retrieval, 1.0)
    assert list(gated.scores[0]) == ["dog", "book", "EOS"]


def test_top3_log_covers_first_ten_steps_only(vectors, lexical):
    records = [Record(lexical["dog"], "SUBJ", vectors.vocabulary.concept(lexical["dog"]), "NONE"),
               Record(lexical["book"], "OBJ", vectors.vocabulary.concept(lexical["book"]), "BOUNDARY"),
               Record(Token("EOS", "EOS", "X", role="EOS"), "EOS", NONE, "EOS")]
    memory = Memory(np.array([[0.3], [0.2], [0.1]]), records)
    decoder = Decoder(memory, vectors, ManualAutomaton(), lambda s: np.ones(1), "A")
    document = [lexical["The"], lexical["dog"], lexical["barked"], lexical["."]] * 4
    result = decoder.run(document, top3_log=True)
    for row in result["trace"]:
        if row["position"] < 10:
            assert [w for w, _ in row["top3_w"]] == ["dog", "book", "EOS"]
            scores = [s for _, s in row["top3_w"]]
            assert scores == sorted(scores, reverse=True)
            assert len(row["top3_b"]) == 3
        else:
            assert "top3_w" not in row and "top3_b" not in row
    plain = decoder.run(document)
    assert all("top3_w" not in row for row in plain["trace"])

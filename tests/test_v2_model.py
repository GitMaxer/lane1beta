from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import sys
from threading import Barrier
import zipfile

import numpy as np
import pytest

from ziwago.v2_spec.config import Config, NONE
from ziwago.v2_spec.data import gold_fields, prompt_tokens
from ziwago.v2_spec.model import FrontierModel
from ziwago.v2_spec.state import Token, State


def corpus():
    return [[Token("Dogs", "dog", "NOUN", "nsubj", 2, "SUBJ"),
             Token("sing", "sing", "VERB", "root", 0, "PRED"),
             Token(".", ".", "PUNCT", "punct", 2, "BOUNDARY")],
            [Token("Birds", "bird", "NOUN", "nsubj", 2, "SUBJ"),
             Token("sing", "sing", "VERB", "root", 0, "PRED"),
             Token(".", ".", "PUNCT", "punct", 2, "BOUNDARY")]]


@pytest.fixture
def model():
    m = FrontierModel(Config(automaton="manual", index_backend="exact", max_steps=10))
    m.fit(corpus())
    return m


def test_all_positions_and_no_current_token_in_key(model):
    assert len(model.memory.records) == 8
    np.testing.assert_array_equal(model.memory.keys[0], model.memory.keys[4])
    assert model.memory.records[3].token.text == "EOS"
    assert model.memory.records[7].token.text == "EOS"
    assert not model.memory.keys.flags.writeable


def test_generate_is_live_causal_frozen_and_bounded(model):
    before = model.fingerprint()
    result = model.generate("Dogs", max_steps=4)
    assert result["steps"] <= 4
    assert result["prompt_tokens"] == ["Dogs"]
    assert result["termination"] in {"eos", "budget", "no_candidates"}
    assert result["trace"]
    assert model.fingerprint() == before
    assert model.generate("Dogs", max_steps=4) == result
    assert not any(name.startswith("ziwago.organism") or name == "ziwago_assistant" for name in sys.modules)


def test_evaluation_frozen_and_real_denominators(model):
    result = model.evaluate(corpus(), trace_limit=1)
    assert result["frozen"]
    assert result["metrics"]["micro_denominator"] >= 8
    assert len(result["traces"]) == 1
    assert result["metrics"]["Acc_w"] < 1
    assert result["seconds_per_1000_tokens"] > 0
    assert sum(v for k, v in result["diagnostics"].items() if k.startswith("stack_depth_")) == result["steps"]
    assert result["traces"][0][0]["unbinding_norms"]["SUBJ"] == 0.0
    assert any(row["unbinding_norms"]["SUBJ"] > 0 for row in result["traces"][0])
    spectrum = model.training_report["lambda_spectrum"]
    assert sum(spectrum["before_counts"]) == sum(spectrum["after_counts"]) == 256
    assert spectrum["delta_norm"] == 0.0


def test_decoder_fields_are_conditioned_on_the_selected_word(model, monkeypatch):
    from ziwago.v2_spec.decoder import Decoder

    state = State(model.vectors, model.automaton, model.config)
    retrieval = model.memory.retrieve(state.key())
    dog_concept = model.vocabulary.concept(model.training_documents[0][0])
    marginals = ({"Dogs": 1.0}, {"PRED": 1.0}, {model.vocabulary.concept(model.training_documents[0][1]): 1.0},
                 {"EOS": 1.0})
    monkeypatch.setattr(model.memory, "retrieve", lambda *a, **k: replace(retrieval, probabilities=marginals))
    decoder = Decoder(model.memory, model.vectors, model.automaton, model.config)
    monkeypatch.setattr(decoder, "scores", lambda *_: ({"Dogs": 1.0}, {}))

    chosen, _, info = decoder.step(state)
    assert chosen == ("Dogs", "SUBJ", dog_concept, "NONE")
    assert any((record.token.text, record.role, record.concept, record.boundary) == chosen
               for record in model.memory.records)
    assert info["diagnostics"]["joint_field_support"] > 0


def test_checkpoint_roundtrip_without_retraining(model, tmp_path, monkeypatch):
    path = tmp_path / "model.npz"
    expected = model.generate("Dogs", max_steps=5)
    model.save(path)
    monkeypatch.setattr(FrontierModel, "fit", lambda *a, **k: pytest.fail("load must not retrain"))
    restored = FrontierModel.load(path)
    assert restored.fingerprint() == model.fingerprint()
    assert restored.generate("Dogs", max_steps=5) == expected
    with pytest.raises(FileExistsError):
        model.save(path)


def _rewrite_checkpoint(path, change):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    change(arrays)
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)


def _npy_bytes(value):
    stream = io.BytesIO()
    np.save(stream, value, allow_pickle=False)
    return stream.getvalue()


@pytest.mark.parametrize("owner_name,name", [("vectors", "W_E"), ("automaton", "W_1")])
def test_fingerprint_covers_dtype_with_identical_bytes(model, owner_name, name):
    owner = getattr(model, owner_name)
    old = getattr(owner, name)
    before = model.fingerprint()
    altered = old.view(np.int64)
    assert altered.shape == old.shape and altered.tobytes() == old.tobytes()
    setattr(owner, name, altered)
    assert model.fingerprint() != before


@pytest.mark.parametrize("field", ["words", "word_ids", "tokens", "concepts", "concept_ids",
                                   "train_concepts", "train_lemmas", "table", "pointer_only"])
def test_fingerprint_covers_frozen_nonarray_state(model, field):
    before = model.fingerprint()
    vocabulary = model.vocabulary
    if field == "words":
        vocabulary.words = tuple(reversed(vocabulary.words))
    elif field == "word_ids":
        vocabulary.word_ids["Dogs"] = vocabulary.word_ids["Birds"]
    elif field == "tokens":
        vocabulary.tokens["Dogs"] = replace(vocabulary.tokens["Dogs"], lemma="wolf")
    elif field == "concepts":
        vocabulary.concepts = tuple(reversed(vocabulary.concepts))
    elif field == "concept_ids":
        vocabulary.concept_ids["dog", "NOUN"] = 256
    elif field == "train_concepts":
        vocabulary.train_concepts = vocabulary.train_concepts | {("wolf", "NOUN")}
    elif field == "train_lemmas":
        vocabulary.train_lemmas = vocabulary.train_lemmas | {"wolf"}
    elif field == "table":
        model.automaton.table["START", "NP"] = ("MOD", "STAY")
    else:
        model.pointer_only = True
    assert model.fingerprint() != before


def test_fingerprint_mappings_are_canonical(model):
    before = model.fingerprint()
    for name in ("word_ids", "tokens", "concept_ids"):
        setattr(model.vocabulary, name, dict(reversed(list(getattr(model.vocabulary, name).items()))))
    model.automaton.table = dict(reversed(list(model.automaton.table.items())))
    assert model.fingerprint() == before


@pytest.mark.parametrize("change", ["lexical", "concept_ranking", "pointer_only"])
def test_checkpoint_metadata_tampering_changes_fingerprint(model, tmp_path, change):
    path = tmp_path / "model.npz"
    model.save(path)

    def tamper(arrays):
        metadata = json.loads(str(arrays["metadata"]))
        if change == "lexical":
            metadata["vocabulary_documents"][0][0]["xpos"] = "NNP"
        elif change == "concept_ranking":
            metadata["vocabulary_documents"][0][0]["lemma"] = "wolf"
        else:
            metadata["pointer_only"] = True
        arrays["metadata"] = np.asarray(json.dumps(metadata))

    _rewrite_checkpoint(path, tamper)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        FrontierModel.load(path)


def test_checkpoint_pointer_only_roundtrip_without_retraining(model, tmp_path, monkeypatch):
    model.pointer_only = True
    expected = model.generate("Dogs", max_steps=5)
    path = tmp_path / "pointer.npz"
    model.save(path)
    monkeypatch.setattr(FrontierModel, "fit", lambda *a, **k: pytest.fail("load must not retrain"))
    monkeypatch.setattr(type(model.automaton), "fit", lambda *a, **k: pytest.fail("load must not refit automaton"))
    monkeypatch.setattr(type(model.memory.index), "fit", lambda *a, **k: pytest.fail("load must not rebuild index"))
    restored = FrontierModel.load(path)
    assert restored.pointer_only is True
    assert restored.fingerprint() == model.fingerprint()
    assert restored.generate("Dogs", max_steps=5) == expected


@pytest.mark.parametrize("name,change", [("vectors/W_E", "dtype"), ("automaton/W_1", "dtype"),
                                        ("memory/keys", "dtype"), ("vectors/W_E", "shape")])
def test_checkpoint_tensor_schema_checked_before_reading_payloads(model, tmp_path, monkeypatch, name, change):
    path = tmp_path / "model.npz"
    model.save(path)

    def tamper(arrays):
        value = arrays[name]
        arrays[name] = value.view(np.int64) if change == "dtype" else value.reshape(1, -1)

    _rewrite_checkpoint(path, tamper)
    original = np.lib.npyio.NpzFile.__getitem__

    def metadata_only(archive, key):
        assert key == "metadata", "Tensor bodies must not be read before schema validation"
        return original(archive, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", metadata_only)
    with pytest.raises(ValueError, match="dtype"):
        FrontierModel.load(path)


def test_checkpoint_save_concurrent_writers_do_not_clobber(model, tmp_path, monkeypatch):
    path = tmp_path / "model.npz"
    unrelated = tmp_path / "model.npz.tmp"
    unrelated.write_bytes(b"not owned by this save")
    publish = os.link
    barrier = Barrier(2, timeout=10)
    temporaries = []

    def competing_link(source, destination):
        temporaries.append(Path(source))
        barrier.wait()
        return publish(source, destination)

    monkeypatch.setattr(os, "link", competing_link)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(model.save, path) for _ in range(2)]
        results, failures = [], []
        for future in futures:
            try:
                results.append(future.result(timeout=20))
            except FileExistsError as error:
                failures.append(error)
    assert len(results) == len(failures) == 1
    assert len(set(temporaries)) == 2
    assert all(not temporary.exists() for temporary in temporaries)
    assert unrelated.read_bytes() == b"not owned by this save"
    assert FrontierModel.load(path).fingerprint() == model.fingerprint()


def test_checkpoint_save_publication_race_preserves_winner(model, tmp_path, monkeypatch):
    path = tmp_path / "model.npz"
    publish = os.link

    def winner_arrives(source, destination):
        Path(destination).write_bytes(b"concurrent winner")
        return publish(source, destination)

    monkeypatch.setattr(os, "link", winner_arrives)
    with pytest.raises(FileExistsError):
        model.save(path)
    assert path.read_bytes() == b"concurrent winner"
    assert set(tmp_path.iterdir()) == {path}


def test_checkpoint_failed_save_cleans_only_owned_temporary(model, tmp_path, monkeypatch):
    path = tmp_path / "model.npz"
    unrelated = tmp_path / "model.npz.tmp"
    unrelated.write_bytes(b"keep")

    def fail_write(*args, **kwargs):
        raise RuntimeError("write failed")

    monkeypatch.setattr(np, "savez_compressed", fail_write)
    with pytest.raises(RuntimeError, match="write failed"):
        model.save(path)
    assert set(tmp_path.iterdir()) == {unrelated}
    assert unrelated.read_bytes() == b"keep"


def test_checkpoint_explicit_budget_boundary_roundtrip(model, tmp_path):
    path = tmp_path / "model.npz"
    model.save(path)
    with zipfile.ZipFile(path) as archive:
        limits = {"max_uncompressed_bytes": sum(info.file_size for info in archive.infolist()),
                  "max_metadata_bytes": archive.getinfo("metadata.npy").file_size,
                  "max_members": len(archive.infolist())}
    assert FrontierModel.load(path, **limits).fingerprint() == model.fingerprint()


@pytest.mark.parametrize("budget", ["max_uncompressed_bytes", "max_metadata_bytes", "max_members"])
def test_checkpoint_budgets_precede_numpy_load(model, tmp_path, monkeypatch, budget):
    path = tmp_path / "model.npz"
    model.save(path)
    with zipfile.ZipFile(path) as archive:
        limits = {"max_uncompressed_bytes": sum(info.file_size for info in archive.infolist()),
                  "max_metadata_bytes": archive.getinfo("metadata.npy").file_size,
                  "max_members": len(archive.infolist())}
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("ZIP bounds must precede NumPy loading"))
    with pytest.raises(ValueError, match="budget"):
        FrontierModel.load(path, **{budget: limits[budget] - 1})


@pytest.mark.parametrize("budget", ["max_uncompressed_bytes", "max_metadata_bytes", "max_members"])
@pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
def test_checkpoint_invalid_budgets_rejected_before_open(tmp_path, budget, invalid):
    with pytest.raises(ValueError, match="positive integer"):
        FrontierModel.load(tmp_path / "absent.npz", **{budget: invalid})


def test_checkpoint_duplicate_zip_members_rejected_before_numpy_load(tmp_path, monkeypatch):
    path = tmp_path / "duplicate.npz"
    data = _npy_bytes(np.asarray("{}"))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("metadata.npy", data)
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("metadata.npy", data)
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("Duplicate members must fail in preflight"))
    with pytest.raises(ValueError, match="Duplicate"):
        FrontierModel.load(path)


@pytest.mark.parametrize("case", ["huge_shape", "negative_shape", "truncated", "object", "structured",
                                  "metadata_huge_dtype", "metadata_nonscalar", "huge_header"])
def test_checkpoint_npy_preflight_rejects_unsafe_allocations(tmp_path, monkeypatch, case):
    path = tmp_path / "unsafe.npz"
    shape, dtype, member = (4,), np.dtype("float64"), "vectors/W_E.npy"
    if case == "huge_shape":
        shape = (2 ** 62, 2 ** 62)
    elif case == "negative_shape":
        shape = (-1,)
    elif case == "object":
        dtype = np.dtype("O")
    elif case == "structured":
        dtype = np.dtype([("value", "float64")])
    elif case == "metadata_huge_dtype":
        shape, dtype, member = (), np.dtype("U100000000"), "metadata.npy"
    elif case == "metadata_nonscalar":
        shape, dtype, member = (2,), np.dtype("U2"), "metadata.npy"
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {"descr": np.lib.format.dtype_to_descr(dtype),
                                                 "fortran_order": False, "shape": shape})
    data = header.getvalue() + b"\x00" * 8
    if case == "huge_header":
        data = b"\x93NUMPY\x02\x00" + (1 << 30).to_bytes(4, "little")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        if member != "metadata.npy":
            archive.writestr("metadata.npy", _npy_bytes(np.asarray("{}")))
        archive.writestr(member, data)
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("Unsafe NPY must fail before NumPy loading"))
    with pytest.raises(ValueError, match="shape/dtype|metadata|header"):
        FrontierModel.load(path)


def test_noise_and_future_suffix_do_not_change_first_query(model):
    one = corpus()[0]
    altered = [one[0], Token("elsewhere", "elsewhere", "ADV", role="MOD")]
    decoder = model._decoder()
    a = decoder.run(one, p_noise=0, trace=True)
    b = decoder.run(altered, p_noise=0, trace=True)
    assert a["trace"][0]["top3"] == b["trace"][0]["top3"]
    noisy = decoder.run(one, p_noise=1, oracle_concept=True)
    assert noisy["diagnostics"]["noise_applied"] == noisy["diagnostics"]["noise_eligible"]


def test_prompt_unknown_no_gold_parser(model):
    parsed = prompt_tokens("Dogs unknownword!", model.vocabulary)
    assert parsed[1].upos == "X"
    assert all(t.head == 0 and t.deprel == "dep" for t in parsed)
    assert parsed[-1].upos == "PUNCT"


def test_config_assets_defaults_and_ablations():
    assert Config.load() == Config()
    base = Config()
    assert not base.ablation("A1").stack_enabled
    assert not base.ablation("A2").semantic_enabled
    assert base.ablation("A3").depletion == "hard"
    assert base.ablation("A4").eos == "hard"
    assert base.ablation("A5").rho_rec == 0
    assert base.ablation("A6").learning == "eprop"
    assert base.ablation("A7").learning == "ff"
    assert base.ablation("A8").index_backend == "exact"
    with pytest.raises(ValueError):
        replace(base, d_key_input=147)


def test_eprop_changes_decay_without_self_retrieval():
    m = FrontierModel(Config(automaton="manual", index_backend="exact", learning="eprop"))
    report = m.fit(corpus() * 4)
    eprop = report["eprop"]
    assert eprop["updates"] == 32
    assert eprop["self_retrieval"] is False
    assert eprop["alpha_delta_norm"] > 0
    assert not m.vectors.alpha.flags.writeable
    assert np.all((m.vectors.lambdas >= .7) & (m.vectors.lambdas <= .95))


@pytest.mark.parametrize("learning", ["ce", "ff", "eprop"])
def test_trained_model_rules_roundtrip_and_live_generation(learning, tmp_path):
    model = FrontierModel(Config(automaton="trained", learning=learning, max_steps=8))
    report = model.fit(corpus())
    assert report["local_learning"]["weight_delta_norm"]["W_state"] > 0
    assert report["local_learning"]["weight_delta_norm"]["W_act"] > 0
    assert (report["local_learning"]["weight_delta_norm"]["W_1"] > 0) == (learning == "ff")
    validation = model.validate(corpus())
    assert validation["replay_backend"] == "exact"
    evaluated = model.evaluate(corpus(), mode="autonomous")
    assert evaluated["frozen"]
    expected = model.generate("Dogs", max_steps=5)
    assert expected["steps"] > 0 and expected["trace"]
    path = tmp_path / f"{learning}.npz"
    model.save(path)
    restored = FrontierModel.load(path)
    assert restored.generate("Dogs", max_steps=5) == expected


def test_hrr_phantom_control_changes_memory():
    a = FrontierModel(Config(automaton="manual", index_backend="exact", hrr_enabled=True))
    b = FrontierModel(Config(automaton="manual", index_backend="exact", hrr_enabled=False))
    a.fit(corpus())
    b.fit(corpus())
    assert not np.allclose(a.memory.keys, b.memory.keys)


def test_invalid_inputs_and_frozen_training(model):
    with pytest.raises(RuntimeError):
        model.fit(corpus())
    with pytest.raises(ValueError):
        model.generate(max_steps=0)
    with pytest.raises(ValueError):
        model.evaluate([])
    with pytest.raises(ValueError):
        model._decoder().run(corpus()[0], p_noise=2)
    assert gold_fields(corpus()[0], model.vocabulary)[-1] == ("EOS", "EOS", NONE, "EOS")


def test_eos_penalty_is_log_scale_and_invalid_state_is_penalized(model):
    state = State(model.vectors, model.automaton, model.config)
    retrieval = model.memory.retrieve(state.key())
    from dataclasses import replace as changed
    from ziwago.v2_spec.state import EOS_TOKEN
    p = ({"EOS": .9, "Dogs": .1}, {"SUBJ": 1.0}, {0: 1.0}, {"EOS": 1.0})
    altered = changed(retrieval, probabilities=p, p_e=p, tokens={"EOS": EOS_TOKEN, "Dogs": corpus()[0][0]})
    scores, _ = model._decoder().scores(state, altered)
    assert np.isfinite(scores["EOS"])
    assert scores["EOS"] < scores["Dogs"]


@pytest.mark.parametrize("condition", ["B0", "B1"])
def test_real_key_controls_use_causal_state_everywhere(condition):
    from ziwago.v2_spec.experiments import make_model

    model = make_model(condition, Config(automaton="manual", index_backend="exact", max_steps=5))
    model.fit(corpus())
    state = State(model.vectors, model.automaton, model.config)
    assert state.surface_words == []
    np.testing.assert_allclose(model.key_function(state), model.memory.keys[0])
    for position, token in enumerate(corpus()[0]):
        state.advance(token, predicted_role=token.role)
        assert state.surface_words == [t.text for t in corpus()[0][:position + 1]][-3:]
        np.testing.assert_allclose(model.key_function(state), model.memory.keys[position + 1])
    state.advance(corpus()[1][0])
    assert state.surface_words == ["Birds"]
    assert state.absolute_pos == 4
    state.reset(eos=True)
    assert state.surface_words == [] and state.absolute_pos == 0
    original = model.evaluate(corpus())["predictions"]
    changed = [replace(t, role="IOBJ", deprel="iobj", head=0) for t in corpus()[0]]
    assert model.evaluate([changed])["predictions"][0] == original[0]
    model.validate(corpus())
    assert model.generate("Dogs", max_steps=2)["steps"] > 0


def test_real_b3_bypasses_automaton_and_survives_checkpoint(tmp_path, monkeypatch):
    from ziwago.v2_spec.experiments import condition_config, make_model
    from ziwago.v2_spec.learning import Automaton

    def forbidden(*args, **kwargs):
        pytest.fail("B3 must never invoke the automaton")

    for method in ("fit", "predict", "probabilities", "manual_successor"):
        monkeypatch.setattr(Automaton, method, forbidden)
    model = make_model("B3", Config(automaton="trained", max_steps=5))
    assert model.config == condition_config("B3", Config(automaton="trained", max_steps=5))
    report = model.fit(corpus())
    assert report["local_learning"]["status"] == "bypassed"
    assert report["local_learning"]["updates"] == 0
    assert not model.config.hrr_enabled and not model.config.semantic_enabled
    left = model.evaluate(corpus())
    right = model.evaluate(corpus(), oracle_concept=True, oracle_boundary=False, p_noise=1.0)
    assert left["predictions"] == right["predictions"]
    assert right["diagnostics"].get("noise_applied", 0) == 0
    assert right["diagnostics"]["applied_boundaries"] == 2
    assert all(row["state"] == "START" and row["depth"] == 0 for doc in left["traces"] for row in doc)
    model.validate(corpus())
    expected = model.generate("Dogs", max_steps=5)
    path = tmp_path / "b3.npz"
    model.save(path)
    restored = FrontierModel.load(path)
    assert restored.retrieval_only
    assert restored.generate("Dogs", max_steps=5) == expected
    state = State(model.vectors, model.automaton, model.config, retrieval_only=True)
    altered = State(model.vectors, model.automaton, model.config, retrieval_only=True)
    for token in corpus()[0]:
        state.advance(token, predicted_role="SUBJ", predicted_concept=0, boundary=True)
        altered.advance(replace(token, role="IOBJ", lemma="irrelevant", upos="X"),
                        predicted_role="IOBJ", predicted_concept=NONE, boundary=False)
        np.testing.assert_array_equal(state.key(), altered.key())
    assert not np.any(state.B) and np.all(state.a == 1.0)


def test_b3_does_not_gate_eos_on_valency():
    from ziwago.v2_spec.experiments import make_model
    from ziwago.v2_spec.state import EOS_TOKEN

    model = make_model("B3", Config(max_steps=3))
    model.fit(corpus())
    state = State(model.vectors, model.automaton, model.config, retrieval_only=True)
    retrieval = model.memory.retrieve(state.key())
    probabilities = ({"EOS": 1.0}, {"EOS": 1.0}, {NONE: 1.0}, {"EOS": 1.0})
    retrieval = replace(retrieval, probabilities=probabilities, tokens={"EOS": EOS_TOKEN})
    scores, _ = model._decoder().scores(state, retrieval)
    assert scores == {"EOS": 0.0}

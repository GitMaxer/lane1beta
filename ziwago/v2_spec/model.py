from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from time import perf_counter
import zipfile

import numpy as np

from ziwago.v1_spec.metrics import retrieval_metrics

from .config import Config, NONE, asset_hashes
from .data import gold_fields, prompt_tokens, tokens_to_dict
from .decoder import Decoder
from .learning import Automaton, gold_actions
from .memory import Memory, Record
from .state import EOS_TOKEN, FixedVectors, State, Token, Vocabulary


def _state_key(state):
    return state.key()


_CHECKPOINT_HEADER_BYTES = 10_000
_CHECKPOINT_MEMORY_DTYPES = {
    "keys": "float64", "semantic_prototypes": "float64",
    "semantic_counts": "int64", "semantic_first_records": "int64",
    "record_nodes": "int64", "index_coarse_centroids": "float64",
    "index_assignments": "int64", "index_codebooks": "float64",
    "index_codes": "uint8", "index_list_offsets": "int64", "index_list_ids": "int64",
}


def _checkpoint_vocabulary(vocabulary):
    """Canonical inference state, not document order or cached gold annotations."""
    return {
        "words": vocabulary.words,
        "word_ids": sorted(vocabulary.word_ids.items()),
        "tokens": {word: asdict(token) for word, token in vocabulary.tokens.items()},
        "concepts": vocabulary.concepts,
        "concept_ids": [[list(concept), slot] for concept, slot in sorted(vocabulary.concept_ids.items())],
        "train_concepts": sorted(vocabulary.train_concepts),
        "train_lemmas": sorted(vocabulary.train_lemmas),
    }


def _checkpoint_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate checkpoint metadata key: {key}")
        result[key] = value
    return result


def _checkpoint_json_constant(value):
    raise ValueError(f"Non-finite checkpoint metadata constant: {value}")


def _checkpoint_headers(stream, *, max_members, max_uncompressed_bytes, max_metadata_bytes):
    """Bound ZIP expansion and every NPY allocation before NumPy reads any array."""
    with zipfile.ZipFile(stream) as archive:
        members = archive.infolist()
        if not 1 <= len(members) <= max_members:
            raise ValueError("Checkpoint ZIP member count exceeds budget")
        names = [member.filename for member in members]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate checkpoint ZIP members")
        if "metadata.npy" not in names or any(
                not name.endswith(".npy") or "\\" in name or
                (name != "metadata.npy" and
                 (len(name.split("/")) != 2 or name.split("/")[0] not in {"vectors", "automaton", "memory"}))
                for name in names):
            raise ValueError("Invalid checkpoint ZIP member names")
        if sum(member.file_size for member in members) > max_uncompressed_bytes:
            raise ValueError("Checkpoint ZIP uncompressed size exceeds budget")
        headers = {}
        for member in members:
            limit = max_metadata_bytes if member.filename == "metadata.npy" else max_uncompressed_bytes
            if member.file_size > limit:
                raise ValueError(f"Checkpoint member exceeds size budget: {member.filename}")
            if member.flag_bits & 1 or member.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
                raise ValueError("Unsupported checkpoint ZIP compression or encryption")
            with archive.open(member) as source:
                version = np.lib.format.read_magic(source)
                if version == (1, 0):
                    length_format, reader = "<H", np.lib.format.read_array_header_1_0
                elif version == (2, 0):
                    length_format, reader = "<I", np.lib.format.read_array_header_2_0
                else:
                    raise ValueError(f"Unsupported checkpoint NPY version: {version}")
                length_bytes = source.read(struct.calcsize(length_format))
                length = struct.unpack(length_format, length_bytes)[0]
                # NumPy's reader checks its limit AFTER reading the header; bound it first.
                if length > _CHECKPOINT_HEADER_BYTES:
                    raise ValueError("Checkpoint NPY header exceeds size budget")
                header = source.read(length)
                shape, _, dtype = reader(io.BytesIO(length_bytes + header),
                                         max_header_size=_CHECKPOINT_HEADER_BYTES)
                if (dtype.hasobject or dtype.fields is not None or dtype.subdtype is not None
                        or dtype.itemsize <= 0 or len(shape) > 32
                        or any(type(dim) is not int or dim < 0 or dim > min(
                            np.iinfo(np.intp).max, limit // dtype.itemsize) for dim in shape)):
                    raise ValueError(f"Invalid checkpoint NPY shape/dtype: {member.filename}")
                if member.filename == "metadata.npy":
                    if shape != () or dtype.kind != "U":
                        raise ValueError("Checkpoint metadata must be a Unicode scalar")
                elif dtype.kind not in "fiu":
                    raise ValueError(f"Invalid checkpoint numeric dtype: {member.filename}")
                size = math.prod(shape) * dtype.itemsize
                if size > limit or size != member.file_size - source.tell():
                    raise ValueError(f"Checkpoint NPY shape/dtype size mismatch: {member.filename}")
                headers[member.filename[:-4]] = (shape, dtype)
        return headers


class FrontierModel:
    def __init__(self, config=None, retrieval_only=False):
        if type(retrieval_only) is not bool:
            raise ValueError("retrieval_only must be a boolean")
        self.config = Config.load() if config is None else config
        self.retrieval_only = retrieval_only
        if retrieval_only:
            self.config = replace(self.config, lambda_m=0.0, lambda_r=0.0, depletion="none", eos="none",
                                  semantic_enabled=False, stack_enabled=False, hrr_enabled=False,
                                  automaton="manual", learning="ce", scheduled_sampling_rate=0.0)
        self.key_function = _state_key
        self.pointer_only = False
        self.fitted = False
        self.training_report = {}

    def fit(self, train_documents):
        if self.fitted:
            raise RuntimeError("A frozen model cannot be trained again; create a new experiment")
        documents = [list(document) for document in train_documents]
        if not documents or any(not document for document in documents):
            raise ValueError("Training requires nonempty documents")
        if any(token.text == "EOS" for doc in documents for token in doc):
            raise ValueError("Supply documents without synthetic EOS; one is appended per document")
        started = perf_counter()
        self.vocabulary = Vocabulary(documents)
        self.vectors = FixedVectors(self.vocabulary, self.config)
        self.automaton = Automaton(self.vectors, self.config)
        if self.retrieval_only:
            self.automaton.report.update(status="bypassed", reason="B3 surface-only retrieval control")
            self.automaton.freeze()
            local_report = self.automaton.report
        elif self.config.scheduled_sampling_rate:
            # The prediction source exists before action-head fitting: construct
            # a train-only, gold-replayed bootstrap datastore, then let the live
            # decoder propose replacement surfaces during the later fit epochs.
            bootstrap_memory = self._build_bootstrap_memory(documents)
            sampler = Decoder(bootstrap_memory, self.vectors, self.automaton, self.config,
                              self.key_function, self.pointer_only, force_exact=True)
            local_report = self.automaton.fit(documents, token_sampler=sampler)
            local_report["scheduled_sampling"]["bootstrap_memory"] = {
                "records": len(bootstrap_memory.records),
                "backend": bootstrap_memory.effective_backend,
                "source": "train-only gold replay with gold stack actions and token fields",
            }
            del sampler, bootstrap_memory
        else:
            local_report = self.automaton.fit(documents)
        lambda_before = self.vectors.lambdas.copy()
        eprop = self._fit_decay(documents) if self.config.learning == "eprop" else {"enabled": False}
        self.vectors.alpha.setflags(write=False)
        lambda_after = self.vectors.lambdas
        histogram_edges = np.linspace(self.config.lambda_min, self.config.lambda_max, 11)
        size = sum(len(document) + 1 for document in documents)
        keys = np.empty((size, self.config.d_z), dtype=np.float64)
        records, labels, row = [], [], 0
        replay_state_mismatches = Counter()
        replay_action_mismatches = Counter()
        gold_pop_legality = Counter()
        for doc_id, document in enumerate(documents):
            state = State(self.vectors, self.automaton, self.config, self.retrieval_only)
            actions = gold_actions(document)
            for position, (token, fields) in enumerate(zip([*document, EOS_TOKEN], gold_fields(document, self.vocabulary))):
                state.prepare_next()
                key = self.key_function(state)
                pre_role, pre_depth = state.r, state.p
                action, gold_depth = actions[position], actions.depths[position]
                gold_context = actions.contexts[position]
                replay_state_mismatches["role"] += int(pre_role != gold_context["role"])
                replay_state_mismatches["depth"] += int(pre_depth != gold_context["depth"])
                if action == "POP":
                    gold_pop_legality["gold_POP"] += 1
                    gold_pop_legality["runtime_closure_ready"] += int(
                        pre_depth > 0 and state.predicate_seen)
                    gold_pop_legality["runtime_closure_not_ready"] += int(
                        pre_depth == 0 or not state.predicate_seen)
                keys[row] = key
                if token.text != "EOS":
                    previous_sample = self.automaton._rollout_sample
                    self.automaton._rollout_sample = (token.role, action)
                    try:
                        replay_transition = state.advance(
                            token, predicted_role=token.role, predicted_concept=fields[2],
                            boundary=fields[3] == "BOUNDARY", forced_action=action)
                        if action != replay_transition["action"]:
                            replay_action_mismatches[f"{action}->{replay_transition['action']}"] += 1
                    finally:
                        self.automaton._rollout_sample = previous_sample
                    state.last_word = token.text
                records.append(Record(token, fields[1], fields[2], fields[3], state=pre_role,
                                      depth=gold_depth, action=action, document=doc_id, position=position))
                labels.append({"document": doc_id, "position": position, "action": action,
                               "depth": gold_depth, "replay_depth": pre_depth})
                row += 1
        self.memory = Memory(keys, records, self.config)
        self.training_documents = documents
        self.stack_labels = labels
        self.fitted = True
        self.training_report = {"config": self.config.report(), "local_learning": local_report,
                                "retrieval_only": self.retrieval_only,
                                "eprop": eprop, "N_mem": size, "documents": len(documents),
                                "training_seconds": perf_counter() - started,
                                "memory_replay": {"source": "gold role/action replay",
                                    "pre_token_context_mismatches": dict(replay_state_mismatches),
                                    "action_mismatches": dict(replay_action_mismatches),
                                    "gold_POP_legality": dict(gold_pop_legality),
                                    "tokens": size},
                                "lambda": lambda_after.tolist(),
                                "lambda_spectrum": {"before": lambda_before.tolist(), "after": lambda_after.tolist(),
                                    "histogram_edges": histogram_edges.tolist(),
                                    "before_counts": np.histogram(lambda_before, histogram_edges)[0].tolist(),
                                    "after_counts": np.histogram(lambda_after, histogram_edges)[0].tolist(),
                                    "delta_norm": float(np.linalg.norm(lambda_after - lambda_before))},
                                "stack_labels_sha256": hashlib.sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest(),
                                "memory": dict(self.memory.report)}
        return self.training_report

    def _build_bootstrap_memory(self, documents):
        """Build the train-only retrieval source required by scheduled sampling."""
        total = sum(len(document) + 1 for document in documents)
        keys = np.empty((total, self.config.d_z), dtype=np.float64)
        records, row = [], 0
        for doc_id, document in enumerate(documents):
            state = State(self.vectors, self.automaton, self.config)
            actions = gold_actions(document, self.config.d_max)
            fields_by_position = gold_fields(document, self.vocabulary)
            for position, (token, fields) in enumerate(zip(
                    [*document, EOS_TOKEN], fields_by_position)):
                state.prepare_next()
                key = self.key_function(state)
                pre_role = state.r
                keys[row] = key
                if token.text != "EOS":
                    previous_sample = self.automaton._rollout_sample
                    self.automaton._rollout_sample = (token.role, actions[position])
                    try:
                        state.advance(token, predicted_role=token.role,
                                      predicted_concept=fields[2],
                                      boundary=fields[3] == "BOUNDARY",
                                      forced_action=actions[position])
                    finally:
                        self.automaton._rollout_sample = previous_sample
                    state.last_word = token.text
                records.append(Record(token, fields[1], fields[2], fields[3], state=pre_role,
                                      depth=actions.depths[position], action=actions[position],
                                      document=doc_id, position=position))
                row += 1
        # Exact search keeps the transient bootstrap small and deterministic.
        return Memory(keys, records, replace(self.config, index_backend="exact"))

    def export_stack_labels(self, path):
        import csv

        self._require_fit()
        path = Path(path)
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("document", "position", "action", "depth", "replay_depth"))
            writer.writeheader()
            writer.writerows(self.stack_labels)
        return {"path": str(path), "sha256": self._file_digest(path), "rows": len(self.stack_labels),
                "version": self.config.version}

    def _fit_decay(self, documents):
        cfg = self.config
        total = sum(len(doc) + 1 for doc in documents)
        keys = np.empty((total, cfg.d_z))
        labels, count, hits = [], 0, 0
        deltas, signals = [], []
        initial = self.vectors.alpha.copy()
        for document in documents:
            state = State(self.vectors, self.automaton, cfg)
            actions = gold_actions(document, cfg.d_max)
            history = deque(maxlen=cfg.eligibility_window)
            for position, (token, fields) in enumerate(zip([*document, EOS_TOKEN], gold_fields(document, self.vocabulary))):
                had_pending_boundary = state.boundary_pending
                state.prepare_next()
                key = self.key_function(state)
                signal = 0.0
                if count:
                    similarities = keys[:count] @ key
                    ids = np.lexsort((np.arange(count), -similarities))[:cfg.k_mem]
                    votes = [Counter() for _ in range(4)]
                    for i in ids:
                        weight = float(np.exp(cfg.gamma * similarities[i]))
                        for f, value in enumerate(labels[i]):
                            votes[f][value] += weight
                    prediction = tuple(max(v, key=v.get) for v in votes)
                    hit = int(prediction == tuple(fields))
                    signal = hit - hits / max(count - 1, 1)
                    hits += hit
                eligibility = np.zeros(cfg.d_vsa)
                for age, previous in enumerate(reversed(history)):
                    eligibility += self.vectors.lambdas ** age * previous
                delta = cfg.eta_lambda * signal * eligibility
                self.vectors.alpha += delta
                deltas.append(float(np.linalg.norm(delta)))
                signals.append(float(signal))
                keys[count] = key
                labels.append(tuple(fields))
                count += 1
                if token.text != "EOS":
                    if had_pending_boundary:
                        history.clear()
                        prior = np.zeros(cfg.d_vsa)
                    else:
                        prior = np.roll(state.h, -1).copy()
                    previous_sample = self.automaton._rollout_sample
                    self.automaton._rollout_sample = (token.role, actions[position])
                    try:
                        state.advance(token, predicted_role=token.role, predicted_concept=fields[2],
                                      boundary=fields[3] == "BOUNDARY",
                                      forced_action=actions[position])
                    finally:
                        self.automaton._rollout_sample = previous_sample
                    history.append(prior)
        return {"enabled": True, "window": cfg.eligibility_window, "updates": count,
                "delta_norms": deltas, "signals": signals, "self_retrieval": False,
                "history_policy": "chronological prior records only; running prior hit baseline",
                "alpha_delta_norm": float(np.linalg.norm(self.vectors.alpha - initial))}

    def _require_fit(self):
        if not self.fitted:
            raise RuntimeError("Fit or load a model before inference")

    def _decoder(self):
        self._require_fit()
        return Decoder(self.memory, self.vectors, self.automaton, self.config,
                       self.key_function, self.pointer_only, retrieval_only=self.retrieval_only)

    def validate(self, dev_documents, modes=("teacher_forcing", "autonomous"),
                 oracle_concept=False, oracle_boundary=False):
        self._require_fit()
        documents = [list(doc) for doc in dev_documents]
        if not documents or any(not doc for doc in documents):
            raise ValueError("Index validation requires held-out documents")
        keys = []

        def capture(state):
            key = self.key_function(state)
            keys.append(key.copy())
            return key

        decoder = Decoder(self.memory, self.vectors, self.automaton, self.config,
                          capture, self.pointer_only, force_exact=True, retrieval_only=self.retrieval_only)
        for mode in modes:
            for document in documents:
                decoder.run(document, mode=mode, oracle_concept=oracle_concept,
                            oracle_boundary=oracle_boundary, trace=False)
        if not keys:
            raise ValueError("Index validation requires at least one replay mode")
        try:
            result = self.memory.validate_index(np.asarray(keys))
        except ValueError:
            result = self.memory.report["validation"]
            if result["reason"] != "Held-out validation requires independent keys, not an all-train-key replay":
                raise
            result["effective_backend"] = self.memory.effective_backend
        return {**result, "replay_modes": list(modes), "oracle_concept": oracle_concept,
                "oracle_boundary": oracle_boundary, "replay_backend": "exact"}

    def evaluate(self, documents, mode="teacher_forcing", oracle_concept=False,
                 oracle_boundary=True, p_noise=0.0, trace_limit=5):
        self._require_fit()
        if trace_limit < 0:
            raise ValueError("trace_limit cannot be negative")
        documents = list(documents)
        if not documents:
            raise ValueError("Evaluation requires held-out documents")
        before = self.fingerprint()
        predictions, gold, traces, counters, diagnostics = [], [], [], Counter(), Counter()
        started = perf_counter()
        eos_tp = eos_fp = eos_fn = 0
        by_length = {}
        decoder = self._decoder()
        for index, document in enumerate(documents):
            result = decoder.run(document, mode, oracle_concept, oracle_boundary, p_noise,
                                 seed=int(np.random.SeedSequence([self.config.seed, index]).generate_state(1)[0]),
                                 trace=index < trace_limit)
            predictions.append(result["predictions"])
            gold.append(result["gold"])
            counters.update(result["counters"])
            diagnostics.update(result["diagnostics"])
            if index < trace_limit:
                traces.append(result["trace"])
            predicted_eos = {i for i, row in enumerate(result["predictions"]) if row[0] == "EOS"}
            expected_eos = {len(document)}
            eos_tp += len(predicted_eos & expected_eos)
            eos_fp += len(predicted_eos - expected_eos)
            eos_fn += len(expected_eos - predicted_eos)
            bucket = str(min((len(document) // 8) * 8, 32))
            by_length.setdefault(bucket, [[], []])
            by_length[bucket][0].append(result["gold"])
            by_length[bucket][1].append(result["predictions"])
        elapsed = perf_counter() - started
        metrics = retrieval_metrics(gold, predictions)
        steps = sum(map(len, predictions))
        metrics.update({"missing_eos_rate": counters["documents_without_eos"] / len(documents),
                        "documents_without_eos_rate": counters["documents_without_eos"] / len(documents),
                        "clause_limit_events_per_document": counters["missing_eos"] / len(documents),
                        "a_empty_fallback_rate": counters["a_empty_fallback"] / max(steps, 1),
                        "stack_overflow_rate": counters["stack_overflow"] / max(steps, 1),
                        "pointer_rate": diagnostics["pointer_steps"] / max(steps, 1),
                        "EOS_F1": 2 * eos_tp / max(2 * eos_tp + eos_fp + eos_fn, 1),
                        "OTHER_share": sum(row[2] == 256 for d in predictions for row in d) / max(steps, 1),
                        "NONE_share": sum(row[2] == NONE for d in predictions for row in d) / max(steps, 1)})
        for name in ("w", "r", "c", "b"):
            metrics[f"pointer_Acc_{name}"] = diagnostics[f"pointer_correct_{name}"] / max(diagnostics["pointer_steps"], 1)
        diagnostics["soft_eos_gap"] = diagnostics["soft_eos_gap_sum"] / max(diagnostics["eos_votes"], 1)
        after = self.fingerprint()
        if after != before:
            raise AssertionError("Evaluation mutated frozen parameters or memory")
        return {"metrics": metrics, "counters": dict(counters), "diagnostics": dict(diagnostics),
                "predictions": predictions, "gold": gold, "traces": traces,
                "by_length": {b: retrieval_metrics(*rows) for b, rows in by_length.items()},
                "seconds": elapsed, "seconds_per_1000_tokens": elapsed * 1000 / max(steps, 1),
                "frozen_fingerprint": before, "frozen": True, "mode": mode,
                "oracle_concept": oracle_concept, "oracle_boundary": oracle_boundary,
                "p_noise": p_noise, "documents": len(documents), "steps": steps,
                "retrieval_only": self.retrieval_only,
                "deviations": ["B3 ignores oracle/noise labels; only consumed surfaces update retrieval context"]
                              if self.retrieval_only else []}

    def generate(self, prompt="", max_steps=None):
        self._require_fit()
        before = self.fingerprint()
        state = State(self.vectors, self.automaton, self.config, self.retrieval_only)
        prefix = prompt_tokens(prompt, self.vocabulary)
        for token in prefix:
            if token.text == "EOS":
                raise ValueError("A prompt cannot contain terminal EOS")
            role = "START" if self.retrieval_only else self.automaton.predict(state, token)[0]
            state.advance(token, predicted_role=role, predicted_concept=self.vocabulary.concept(token))
            state.last_word = token.text
        result = self._decoder().run(mode="autonomous", state=state, max_steps=max_steps)
        words = [row[0] for row in result["predictions"] if row[0] != "EOS"]
        rendered = ["." if w == "BOUNDARY_CANDIDATE" else w for w in words]
        text = " ".join(rendered)
        for mark in (".", ",", "!", "?", ";", ":"):
            text = text.replace(" " + mark, mark)
        if self.fingerprint() != before:
            raise AssertionError("Generation mutated frozen model")
        return {**result, "text": text, "tokens": words,
                "prompt_tokens": [token.text for token in prefix], "frozen_fingerprint": before}

    def fingerprint(self):
        self._require_fit()
        frozen = {"config": asdict(self.config), "vocabulary": _checkpoint_vocabulary(self.vocabulary),
                  "pointer_only": self.pointer_only, "retrieval_only": self.retrieval_only,
                  "automaton_trained": self.automaton.trained,
                  "automaton_joint_trained": self.automaton.joint_trained,
                  "index_gate": self.memory._validation,
                  "automaton_table": [[list(key), list(value)]
                                      for key, value in sorted(self.automaton.table.items())]}
        checksum = hashlib.sha256(json.dumps(frozen, sort_keys=True, separators=(",", ":"),
                                            allow_nan=False).encode("utf-8"))
        checksum.update(self.memory.fingerprint().encode())
        for owner_name, owner in (("vectors", self.vectors), ("automaton", self.automaton)):
            for name, value in sorted(vars(owner).items()):
                if isinstance(value, np.ndarray):
                    checksum.update(json.dumps([owner_name, name, value.dtype.str, list(value.shape)]).encode())
                    checksum.update(value.tobytes(order="C"))
        checksum.update(json.dumps(asset_hashes(), sort_keys=True).encode())
        return checksum.hexdigest()

    def save(self, path):
        self._require_fit()
        if self.key_function is not _state_key:
            raise ValueError("Custom baseline keys are experiment-only and cannot be saved as a full model")
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite an existing checkpoint: {path}")
        if not path.parent.is_dir():
            raise FileNotFoundError(path.parent)
        memory = self.memory.state_dict()
        arrays = {f"memory/{k}": v for k, v in memory["arrays"].items()}
        for owner_name, owner in (("vectors", self.vectors), ("automaton", self.automaton)):
            for name, value in vars(owner).items():
                if isinstance(value, np.ndarray):
                    arrays[f"{owner_name}/{name}"] = value
        metadata = {"schema": 1, "config": asdict(self.config), "assets": asset_hashes(),
                    "vocabulary_documents": tokens_to_dict(self.training_documents),
                    "memory": memory["metadata"], "training_report": self.training_report,
                    "automaton_updates": self.automaton.updates,
                    "automaton_joint_trained": self.automaton.joint_trained,
                    "stack_labels": self.stack_labels,
                    "fingerprint": self.fingerprint(), "pointer_only": self.pointer_only,
                    "retrieval_only": self.retrieval_only}
        arrays["metadata"] = np.asarray(json.dumps(metadata, ensure_ascii=False, allow_nan=False))
        fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez_compressed(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            # The initial existence check is only a fast path. Linking publishes the
            # completed file atomically and fails if another writer won the name.
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return {"path": str(path), "sha256": self._file_digest(path), "bytes": path.stat().st_size}

    @staticmethod
    def _file_digest(path):
        with Path(path).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    @classmethod
    def load(cls, path, *, max_uncompressed_bytes=1 << 30, max_metadata_bytes=128 << 20,
             max_members=128):
        """Load without training; budgets cover ZIP expansion, not total process RAM.

        The metadata budget includes its Unicode NPY storage and header. All NPY
        headers are limited to 10,000 bytes; pickle/object arrays are never allowed.
        """
        for name, value in (("max_uncompressed_bytes", max_uncompressed_bytes),
                            ("max_metadata_bytes", max_metadata_bytes), ("max_members", max_members)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        try:
            # Reuse the same open file across preflight and loading (no path reopen).
            with Path(path).open("rb") as stream:
                headers = _checkpoint_headers(stream, max_members=max_members,
                                              max_uncompressed_bytes=max_uncompressed_bytes,
                                              max_metadata_bytes=max_metadata_bytes)
                stream.seek(0)
                with np.load(stream, allow_pickle=False, max_header_size=_CHECKPOINT_HEADER_BYTES) as archive:
                    metadata = json.loads(str(archive["metadata"]), object_pairs_hook=_checkpoint_json_object,
                                          parse_constant=_checkpoint_json_constant)
                    if metadata["schema"] != 1 or metadata["assets"] != asset_hashes():
                        raise ValueError("Checkpoint schema or static asset checksums differ")
                    if type(metadata["pointer_only"]) is not bool:
                        raise ValueError("Checkpoint pointer_only must be a boolean")
                    if type(metadata["automaton_joint_trained"]) is not bool:
                        raise ValueError("Checkpoint joint-head migration flag must be a boolean")
                    model = cls(Config(**metadata["config"]), retrieval_only=metadata["retrieval_only"])
                    if asdict(model.config) != metadata["config"]:
                        raise ValueError("Checkpoint retrieval-only configuration is inconsistent")
                    model.training_documents = [[Token(**t) for t in doc]
                                                for doc in metadata["vocabulary_documents"]]
                    model.vocabulary = Vocabulary(model.training_documents)
                    # Check the only vocabulary-sized constructor allocation before creating it.
                    if headers.get("vectors/e_w") != ((len(model.vocabulary.words), model.config.d_embedding),
                                                       np.dtype("float64")):
                        raise ValueError("Invalid checkpoint tensor shape/dtype: vectors/e_w")
                    model.vectors = FixedVectors(model.vocabulary, model.config)
                    model.automaton = Automaton(model.vectors, model.config)
                    owners = (("vectors", model.vectors), ("automaton", model.automaton))
                    expected = {f"{owner_name}/{name}": (old.shape, old.dtype)
                                for owner_name, owner in owners for name, old in vars(owner).items()
                                if isinstance(old, np.ndarray)}
                    memory_names = {f"memory/{name}" for name in _CHECKPOINT_MEMORY_DTYPES}
                    if set(headers) != set(expected) | memory_names | {"metadata"}:
                        raise ValueError("Unexpected or missing checkpoint arrays")
                    for name, layout in expected.items():
                        if headers[name] != layout:
                            raise ValueError(f"Invalid checkpoint tensor shape/dtype: {name}")
                    for name, dtype in _CHECKPOINT_MEMORY_DTYPES.items():
                        if headers[f"memory/{name}"][1] != np.dtype(dtype):
                            raise ValueError(f"Invalid checkpoint memory dtype: {name}")
                    for owner_name, owner in owners:
                        for name, old in list(vars(owner).items()):
                            if not isinstance(old, np.ndarray):
                                continue
                            value = archive[f"{owner_name}/{name}"]
                            if value.shape != old.shape or value.dtype != old.dtype or not np.isfinite(value).all():
                                raise ValueError(f"Invalid checkpoint tensor {owner_name}/{name}")
                            value.setflags(write=False)
                            setattr(owner, name, value)
                    payload = {"metadata": metadata["memory"],
                               "arrays": {name: archive[f"memory/{name}"] for name in _CHECKPOINT_MEMORY_DTYPES}}
                    model.memory = Memory.from_state_dict(payload, model.config)
                    model.automaton.updates = metadata["automaton_updates"]
                    model.automaton.joint_trained = metadata["automaton_joint_trained"]
                    model.automaton.freeze()
                    model.automaton.report = metadata["training_report"]["local_learning"]
                    model.training_report = metadata["training_report"]
                    model.stack_labels = metadata["stack_labels"]
                    model.pointer_only = metadata["pointer_only"]
                    model.fitted = True
                    if model.fingerprint() != metadata["fingerprint"]:
                        raise ValueError("Checkpoint content fingerprint mismatch")
                    return model
        except (KeyError, TypeError, IndexError, OverflowError, EOFError, struct.error,
                zipfile.BadZipFile, UnicodeError, RecursionError) as error:
            raise ValueError("Malformed model checkpoint") from error

"""Callable section-17 controls, paired statistics and deliberately non-smoke acceptance.

No corpus loading, model construction or experiment is performed on import.  The
small C fixtures are regression probes, never an acceptance dataset.  Gold roles
and closure annotations below are targets only, not decoder inputs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from numbers import Real
from time import perf_counter

import numpy as np

from .config import Config, HARD, NONE, OTHER
from ziwago.v1_spec.metrics import retrieval_metrics

SEEDS = (1, 2, 3)
NOISES = (0.0, 0.05, 0.10, 0.20, 0.30)
MODES = ("teacher_forcing", "autonomous")
CONDITIONS = ("full", *(f"B{i}" for i in range(7)), *(f"A{i}" for i in range(1, 9)))
FRONTIER_CONDITIONS = tuple(c for c in CONDITIONS if c not in {"B2", "B4", "B5", "B6"})
CONSTRUCTIONS = tuple(f"C{i}" for i in range(1, 11))
TERMINATION_COUNTER_SEMANTICS = {
    "early_eos": "EOS emissions before the gold EOS position; teacher forcing may count several per document",
    "documents_without_eos": "Documents whose final prediction is not EOS, even if EOS was predicted earlier under teacher forcing",
    "budget_exhausted": "Autonomous documents exhausting their declared step budget without EOS; not teacher-forcing completion",
}
FIELDS = ("w", "r", "c", "b", "joint")
REGIME_FIELDS = ("dataset", "construction", "automaton", "mode", "oracle_concept",
                 "oracle_boundary", "p_noise", "comparison_id")
LABELS = {
    "full": "v2 full",
    "B0": "frozen random past-context keys; other v2 mechanisms retained",
    "B1": "position-only sinusoidal keys; other v2 mechanisms retained",
    "B2": "train-only surface Markov, order 3 with suffix backoff",
    "B3": "kNN-only control, no external LM interpolation partner",
    "B4": "v1 manual retrieval, hard C depletion/EOS, oracle boundary",
    "B5": "local RetoMaton-style adjacent-record traversal; not a paper replica",
    "B6": "v1 trained C decoder via current v1 API",
    "A1": "no stack", "A2": "no semantic bank", "A3": "hard depletion",
    "A4": "hard EOS", "A5": "no recovery", "A6": "e-prop decay learning",
    "A7": "Forward-Forward", "A8": "exact index",
}


class UnsupportedCondition(RuntimeError):
    """A missing baseline/regime is reported, never replaced with made-up scores."""


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, default=_json_default,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _documents(documents):
    docs = [list(doc) for doc in documents]
    if not docs or any(not doc for doc in docs):
        raise ValueError("A nonempty collection of nonempty documents is required")
    if any(t.text == "EOS" for doc in docs for t in doc):
        raise ValueError("Input documents exclude synthetic EOS; the evaluator adds exactly one")
    return docs


def random_key(state, seed=1, dimension=128):
    """Pure, order-independent random mapping of past surfaces and absolute position."""
    if not hasattr(state, "surface_words"):
        raise UnsupportedCondition("B0 requires State.surface_words, updated after every consumed token (also during validation)")
    payload = (int(seed), int(state.absolute_pos), tuple(state.surface_words))
    entropy = int.from_bytes(hashlib.sha256(json.dumps(payload, ensure_ascii=False,
                              separators=(",", ":")).encode("utf-8")).digest()[:16], "little")
    vector = np.random.default_rng(entropy).standard_normal(dimension)
    return vector / np.linalg.norm(vector)


def position_key(state, dimension=128):
    """Only the actual pre-token position; neither surfaces nor oracle labels are read."""
    position = int(state.absolute_pos)
    frequencies = np.exp(-np.log(10000.0) * np.arange((dimension + 1) // 2) * 2 / dimension)
    vector = np.empty(dimension, dtype=np.float64)
    vector[0::2] = np.sin(position * frequencies)
    vector[1::2] = np.cos(position * frequencies[:dimension // 2])
    return vector / np.linalg.norm(vector)


def condition_config(condition, config=None):
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    config = config or Config.load()
    if condition == "full" or condition.startswith("A"):
        return config.ablation(condition)
    if condition == "B3":
        return replace(config, lambda_m=0.0, lambda_r=0.0, depletion="none", eos="none",
                       semantic_enabled=False, stack_enabled=False, hrr_enabled=False,
                       automaton="manual", learning="ce")
    return config


def make_model(condition="full", config=None, frontier_factory=None):
    config = condition_config(condition, config)
    if condition == "B2":
        return SurfaceMarkov(config)
    if condition == "B5":
        return PointerModel(config)
    if condition in {"B4", "B6"}:
        return V1Baseline(condition, config)
    if frontier_factory is None:
        from .model import FrontierModel
        frontier_factory = FrontierModel
    if condition == "B3":
        # Required contract: this mode bypasses automaton, depletion and EOS
        # scores, while retaining causal SSM retrieval features.
        import inspect
        signature = inspect.signature(frontier_factory)
        if "retrieval_only" not in signature.parameters and not any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
            raise UnsupportedCondition("B3 requires FrontierModel(config, retrieval_only=True), with no automaton/depletion/EOS scoring")
        model = frontier_factory(config, retrieval_only=True)
    else:
        model = frontier_factory(config)
    if condition in {"B0", "B1"}:
        if not hasattr(model, "key_function"):
            raise UnsupportedCondition("FrontierModel.key_function must be used by BOTH replay and decoding")
        model.key_function = ((lambda state: random_key(state, config.seed, config.d_z))
                              if condition == "B0" else
                              (lambda state: position_key(state, config.d_z)))
    return model


class SurfaceVocabulary:
    """Same train-ranked 256 concept slots as v2, without a state/model dependency."""
    content = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV", "PRON", "NUM"})

    def __init__(self, documents):
        tokens = [t for doc in documents for t in doc]
        counts = Counter((t.lemma, t.upos) for t in tokens if t.upos in self.content)
        self.concepts = tuple(sorted(counts, key=lambda c: (-counts[c], c))[:256])
        self.ids = {c: i for i, c in enumerate(self.concepts)}
        self.tokens = {t.text: t for t in tokens}

    def concept(self, token):
        if token.upos not in self.content or token.text in {"EOS", "BOUNDARY"}:
            return NONE
        return self.ids.get((token.lemma, token.upos), OTHER)

    def shares(self, documents):
        tokens = [t for doc in documents for t in doc]
        concepts = [self.concept(t) for t in tokens]
        return {"OTHER_share": sum(c == OTHER for c in concepts) / len(tokens),
                "NONE_share": sum(c == NONE for c in concepts) / len(tokens)}


def common_gold(document, vocabulary):
    return [(t.text, t.role, vocabulary.concept(t), "BOUNDARY" if t.text in HARD else "NONE")
            for t in document] + [("EOS", "EOS", NONE, "EOS")]


def evaluation_summary(gold, predictions):
    """All full rows/EOS retained; absent AND extra predictions count as failures."""
    gold = [[tuple(row) for row in doc] for doc in gold]
    predictions = [[tuple(row) for row in doc] for doc in predictions]
    result = retrieval_metrics(gold, predictions)
    hits = sum(i < len(g) and g[i][0] == "EOS" for g, p in zip(gold, predictions)
               for i, row in enumerate(p) if row[0] == "EOS")
    emitted = sum(row[0] == "EOS" for p in predictions for row in p)
    precision = hits / emitted if emitted else 0.0
    recall = hits / len(gold)
    result.update(EOS_precision=precision, EOS_recall=recall,
                  EOS_F1=2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    lengths = {}
    for name, low, high in (("1-8", 1, 8), ("9-16", 9, 16), ("17-32", 17, 32), ("33+", 33, float("inf"))):
        indices = [i for i, g in enumerate(gold) if low <= len(g) <= high]
        if indices:
            lengths[name] = retrieval_metrics([gold[i] for i in indices], [predictions[i] for i in indices])
    result["by_length_including_EOS"] = lengths
    # A descriptive drift statistic, not a claimed semantic-drift measurement.
    early, late = [], []
    for g, p in zip(gold, predictions):
        n = max(len(g), len(p))
        for i in range(n):
            hit = i < len(g) and i < len(p) and g[i] == p[i]
            (early if i < n / 2 else late).append(int(hit))
    result["drift_late_minus_early_joint_error"] = ((1 - float(np.mean(late))) - (1 - float(np.mean(early)))
                                                  if early and late else 0.0)
    return result


class SurfaceMarkov:
    """B2: surfaces select the next word; train-only annotations label that word."""
    condition = "B2"

    def __init__(self, config=None):
        self.config = config or Config.load()
        self.training_report = None

    def fit(self, train_documents):
        started = perf_counter()
        docs = _documents(train_documents)
        self.vocabulary = SurfaceVocabulary(docs)
        self.counts, self.labels = defaultdict(Counter), defaultdict(Counter)
        for doc in docs:
            history = []
            for row in common_gold(doc, self.vocabulary):
                for order in range(min(3, len(history)) + 1):
                    context = tuple(history[-order:]) if order else ()
                    self.counts[context][row[0]] += 1
                    self.labels[context, row[0]][tuple(row)] += 1
                history.append(row[0])
        self.training_report = {"status": "complete", "condition": self.condition,
                                "documents": len(docs), "records_including_EOS": sum(len(d) + 1 for d in docs),
                                "order": 3, "fit_seconds": perf_counter() - started,
                                "label_source": "train only; no current gold token is read before prediction",
                                "index_backend": "not_applicable", "automaton": "not_applicable",
                                "used_config_parameters": ["max_steps"]}
        return self.training_report

    def _require_fit(self):
        if self.training_report is None:
            raise RuntimeError("fit must precede inference")

    def validate(self, dev_documents):
        self._require_fit()
        docs = _documents(dev_documents)
        return {"status": "not_applicable", "reason": "Surface counts have no approximate index",
                "documents": len(docs), "recall_at_32": None}

    @staticmethod
    def _winner(counts):
        return min(counts, key=lambda item: (-counts[item], repr(item)))

    def _predict(self, history, cursor):
        for order in range(min(3, len(history)), -1, -1):
            context = tuple(history[-order:]) if order else ()
            if context in self.counts:
                word = self._winner(self.counts[context])
                row = self._winner(self.labels[context, word])
                return row, {"route": "surface", "order": order, "context": list(context)}, None
        raise RuntimeError("Empty train distribution")

    def _consume(self, selection, word):
        return None

    def evaluate(self, documents, mode="teacher_forcing", oracle_concept=False,
                 oracle_boundary=True, p_noise=0.0, trace_limit=5):
        self._require_fit()
        if mode not in MODES or not 0 <= p_noise <= 1 or trace_limit < 0:
            raise ValueError("Invalid evaluation regime or trace budget")
        docs = _documents(documents)
        started, predictions, traces = perf_counter(), [], []
        counters = Counter({"early_eos": 0, "documents_without_eos": 0, "budget_exhausted": 0})
        diagnostics = Counter()
        for index, doc in enumerate(docs):
            history, predicted, trace, cursor = [], [], [], None
            limit = len(doc) + 1 if mode == "teacher_forcing" else self.config.max_steps
            for position in range(limit):
                row, detail, selection = self._predict(history, cursor)
                row = tuple(row)
                predicted.append(row)
                route = detail["route"]
                diagnostics[f"route_{route}"] += 1
                if route == "pointer":
                    diagnostics["pointer_queries"] += 1
                    diagnostics["pointer_joint_hits"] += int(row == common_gold(doc, self.vocabulary)[position]
                                                             if position <= len(doc) else False)
                if row[0] == "EOS" and position < len(doc):
                    counters["early_eos"] += 1
                if index < trace_limit:
                    trace.append({"position": position, "prediction": row, **detail})
                if mode == "autonomous" and row[0] == "EOS":
                    break
                # Causal invariant: the teacher token is accessed only AFTER _predict.
                consumed = doc[position].text if mode == "teacher_forcing" and position < len(doc) else row[0]
                history.append(consumed)
                cursor = self._consume(selection, consumed)
            unfinished = int(not predicted or predicted[-1][0] != "EOS")
            counters["documents_without_eos"] += unfinished
            counters["budget_exhausted"] += int(mode == "autonomous" and unfinished)
            predictions.append(predicted)
            if index < trace_limit:
                traces.append({"document_index0": index, "steps": trace})
        gold = [common_gold(doc, self.vocabulary) for doc in docs]
        seconds = perf_counter() - started
        steps = sum(map(len, predictions))
        return {**evaluation_summary(gold, predictions), "predictions": predictions, "gold": gold,
                "traces": traces, "counters": dict(counters), "diagnostics": dict(diagnostics),
                "documents": len(docs), "steps": steps, "generation_seconds": seconds,
                "seconds_per_1000_tokens": seconds * 1000 / max(1, steps),
                "shares": self.vocabulary.shares(docs),
                "documents_without_eos_rate": counters["documents_without_eos"] / len(docs),
                "counter_semantics": dict(TERMINATION_COUNTER_SEMANTICS),
                "not_applicable_counters": ["a_empty_fallback", "invalid_eos_attempt", "stack_overflow",
                                            "premature_eos", "missing_eos"],
                "deviations": ["No automaton, valency or depletion/EOS gate; all emitted EOS are scored",
                               "oracle_concept/oracle_boundary/p_noise do not affect a surface-only control",
                               "Exact surface datastore/counts, not IVFPQ"]}

    def generate(self, prompt="", max_steps=None):
        self._require_fit()
        from .data import prompt_tokens
        budget = self.config.max_steps if max_steps is None else max_steps
        if not isinstance(budget, int) or budget < 1:
            raise ValueError("max_steps must be positive")
        tokens = prompt_tokens(prompt, self.vocabulary)
        history, cursor = [], None
        for token in tokens:
            _, _, selection = self._predict(history, cursor)
            history.append(token.text)
            cursor = self._consume(selection, token.text)
        emitted, trace = [], []
        for position in range(budget):
            row, detail, selection = self._predict(history, cursor)
            emitted.append(row[0])
            trace.append({"position": position, "prediction": row, **detail})
            if row[0] == "EOS":
                break
            history.append(row[0])
            cursor = self._consume(selection, row[0])
        ended = bool(emitted and emitted[-1] == "EOS")
        return {"text": " ".join(word for word in emitted if word != "EOS"), "tokens": emitted,
                "trace": trace, "counters": {"documents_without_eos": int(not ended),
                                             "budget_exhausted": int(not ended)},
                "counter_semantics": {k: v for k, v in TERMINATION_COUNTER_SEMANTICS.items() if k != "early_eos"},
                "not_applicable_counters": ["early_eos", "premature_eos", "missing_eos",
                                            "a_empty_fallback", "invalid_eos_attempt", "stack_overflow"],
                "termination": "EOS" if ended else "max_steps", "max_steps": budget}

    def fingerprint(self):
        self._require_fit()
        return fingerprint({"config": asdict(self.config), "concepts": self.vocabulary.concepts,
                            "counts": sorted((repr(k), sorted(v.items())) for k, v in self.counts.items()),
                            "labels": sorted((repr(k), sorted(v.items())) for k, v in self.labels.items())})


class PointerModel(SurfaceMarkov):
    """B5: real adjacent TRAIN-record pointers, exact global kNN fallback.

    Keys are normalized position-tagged hashes of the last three surface words;
    no v2 automaton/SSM/semantic bank is smuggled into this standalone control.
    It is intentionally not labelled an exact reproduction of RetoMaton.
    """
    condition = "B5"

    def _surface_key(self, history):
        vector = np.zeros(self.config.d_z, dtype=np.float64)
        for offset, word in enumerate(reversed(history[-3:])):
            raw = hashlib.sha256(f"{self.config.seed}:{offset}:{word}".encode("utf-8")).digest()
            rng = np.random.default_rng(int.from_bytes(raw[:16], "little"))
            vector += rng.standard_normal(self.config.d_z) / (offset + 1)
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def fit(self, train_documents):
        started = perf_counter()
        docs = _documents(train_documents)
        self.vocabulary = SurfaceVocabulary(docs)
        keys, self.records, successors = [], [], []
        for doc in docs:
            history = []
            for row in common_gold(doc, self.vocabulary):
                keys.append(self._surface_key(history))
                self.records.append(tuple(row))
                successors.append(len(self.records) if row[0] != "EOS" else -1)
                history.append(row[0])
        self.keys = np.stack(keys)
        self.successors = np.asarray(successors, dtype=np.int64)
        self.keys.setflags(write=False)
        self.successors.setflags(write=False)
        self.training_report = {"status": "complete", "condition": "B5", "documents": len(docs),
                                "records_including_EOS": len(self.records),
                                "fit_seconds": perf_counter() - started, "index_backend": "exact",
                                "label": LABELS["B5"], "cross_document_pointers": 0,
                                "key": "normalized train-independent seeded surface hash, last 3 tokens",
                                "theta_agree": self.config.theta_agree, "theta_h": self.config.theta_h,
                                "used_config_parameters": ["seed", "d_z", "gamma", "k_mem", "theta_agree", "theta_h", "max_steps"]}
        return self.training_report

    def validate(self, dev_documents):
        self._require_fit()
        docs = _documents(dev_documents)
        return {"status": "not_applicable", "documents": len(docs), "recall_at_32": None,
                "reason": "B5 performs exact global search; no approximate index recall is claimed"}

    def _predict(self, history, cursor):
        key = self._surface_key(history)
        route, ids = "global", None
        if cursor is not None and len(cursor):
            candidate_ids = np.unique(self.successors[np.asarray(cursor, dtype=int)])
            candidate_ids = candidate_ids[candidate_ids >= 0]
            if len(candidate_ids):
                scores = self.keys[candidate_ids] @ key
                weights = np.exp(self.config.gamma * (scores - scores.max()))
                weights /= weights.sum()
                entropy = -float(np.sum(weights * np.log(np.maximum(weights, 1e-300))))
                if float(scores.max()) > self.config.theta_agree and entropy < self.config.theta_h:
                    route, ids = "pointer", candidate_ids
        if ids is None:
            ids = np.arange(len(self.records))
        scores = self.keys[ids] @ key
        order = np.lexsort((ids, -scores))[:self.config.k_mem]
        selected, selected_scores = ids[order], scores[order]
        weights = np.exp(self.config.gamma * (selected_scores - selected_scores.max()))
        votes = [Counter() for _ in range(4)]
        for index, weight in zip(selected, weights):
            for field, value in enumerate(self.records[int(index)]):
                votes[field][value] += float(weight)
        row = tuple(self._winner(vote) for vote in votes)
        return row, {"route": route, "selected_train_records": selected.tolist(),
                     "max_cosine": float(selected_scores.max())}, selected

    def _consume(self, selection, word):
        return [int(i) for i in selection if self.records[int(i)][0] == word]

    def fingerprint(self):
        self._require_fit()
        return fingerprint({"config": asdict(self.config), "records": self.records,
                            "keys_sha256": hashlib.sha256(self.keys.tobytes()).hexdigest(),
                            "successors": self.successors})


class V1Baseline:
    """Adapter to the existing v1 API; never trains or pads a fake vocabulary."""
    def __init__(self, condition, config=None):
        if condition not in {"B4", "B6"}:
            raise ValueError(condition)
        self.condition, self.config = condition, config or Config.load()
        self.training_report = None

    @staticmethod
    def _adapt(documents):
        from ziwago.v1_spec.state import Token
        return [[Token(t.text, t.lemma, t.upos, t.deprel, t.head,
                       "MOD" if t.role == "REL" else t.role) for t in doc] for doc in documents]

    def fit(self, train_documents):
        from ziwago.v1_spec.state import Vocabulary, FixedVectors, ManualAutomaton, TrainedAutomaton
        from ziwago.v1_spec.memory import Memory, training_transitions
        from ziwago.v1_spec.decoder import Decoder
        started = perf_counter()
        original = _documents(train_documents)
        docs = self._adapt(original)
        unique = len({(t.lemma, t.upos) for doc in docs for t in doc if t.upos in SurfaceVocabulary.content})
        if unique < 255:
            self.training_report = {"status": "unsupported", "condition": self.condition,
                                    "reason": f"v1 Vocabulary requires >=255 distinct train concepts; got {unique}"}
            return self.training_report
        self.vocabulary = Vocabulary(docs)
        self.common_vocabulary = SurfaceVocabulary(original)
        self.vectors = FixedVectors(self.vocabulary, self.config.seed)
        self.automaton = ManualAutomaton() if self.condition == "B4" else TrainedAutomaton(self.vectors)
        telemetry = ({"trained": False} if self.condition == "B4" else
                     self.automaton.fit(training_transitions(docs, self.vocabulary)))
        key = lambda state: state.key("C")
        self.memory = Memory.build(docs, self.vectors, self.automaton, key)
        self.decoder = Decoder(self.memory, self.vectors, self.automaton, key, "C", gamma=self.config.gamma)
        self.training_report = {"status": "complete", "condition": self.condition,
                                "documents": len(docs), "telemetry": telemetry,
                                "memory": self.memory.telemetry(), "fit_seconds": perf_counter() - started,
                                "effective_automaton": "manual" if self.condition == "B4" else "trained",
                                "effective_index_backend": "exact", "autonomous_max_steps": 32,
                                "used_config_parameters": ["seed", "gamma"],
                                "deviations": ["v1 fixed 255 concepts and native training schedule retained",
                                               "REL training labels (if any) map to MOD in v1",
                                               "No v1.0.1 IDF or v1.0.2 EOS patch enabled"]}
        return self.training_report

    def _require_fit(self):
        if not self.training_report:
            raise RuntimeError("fit must precede inference")
        if self.training_report["status"] != "complete":
            raise UnsupportedCondition(self.training_report["reason"])

    def validate(self, dev_documents):
        self._require_fit()
        docs = _documents(dev_documents)
        return {"status": "not_applicable", "reason": "Native v1 exact index; not an IVFPQ measurement",
                "recall_at_32": None, "documents": len(docs)}

    def evaluate(self, documents, mode="teacher_forcing", oracle_concept=False,
                 oracle_boundary=True, p_noise=0.0, trace_limit=5):
        from ziwago.v1_spec.memory import gold_fields
        from ziwago.v1_spec.state import NONE as V1_NONE, OTHER as V1_OTHER
        self._require_fit()
        if oracle_concept:
            raise UnsupportedCondition("Current v1 Decoder.run has no oracle-concept update hook")
        if self.condition == "B4" and not oracle_boundary:
            raise UnsupportedCondition("B4 is manual + oracle-boundary by definition")
        if mode not in MODES or not 0 <= p_noise <= 1 or trace_limit < 0:
            raise ValueError("Invalid evaluation regime or trace budget")
        original = _documents(documents)
        docs = self._adapt(original)
        predictions, native, native_gold, traces = [], [], [], []
        native_counters, diagnostics = Counter(), Counter()
        counters = Counter({"early_eos": 0, "documents_without_eos": 0, "budget_exhausted": 0})
        started = perf_counter()
        for index, doc in enumerate(docs):
            seed = int(np.random.SeedSequence([self.config.seed, index]).generate_state(1)[0])
            result = self.decoder.run(doc, mode=mode, p_noise=p_noise, seed=seed,
                                      oracle_boundary=oracle_boundary)
            rows = [tuple(row) for row in result["predictions"]]
            native.append(rows)
            native_gold.append(gold_fields(doc, self.vocabulary))
            converted = []
            for word, role, concept, boundary in rows:
                concept = NONE if concept == V1_NONE else OTHER if concept == V1_OTHER else concept
                # v1 predicts PRE-token boundary, v2 CURRENT-token boundary. Only
                # predicted surfaces (never gold punctuation) permit translation.
                current_boundary = ("EOS" if word == "EOS" else "BOUNDARY" if word in HARD else "NONE")
                converted.append((word, role, concept, current_boundary))
            predictions.append(converted)
            native_counters.update(result["counters"])
            # Native v1 EOS counters are NOT the v2 soft-coverage/clause counters.
            counters.update({k: v for k, v in result["counters"].items()
                             if k not in {"premature_eos", "missing_eos"}})
            counters["early_eos"] += sum(row[0] == "EOS" and pos < len(doc) for pos, row in enumerate(rows))
            unfinished = int(not rows or rows[-1][0] != "EOS")
            counters["documents_without_eos"] += unfinished
            counters["budget_exhausted"] += int(mode == "autonomous" and unfinished
                                                 and len(rows) == 32 and rows[-1][0] is not None)
            for name, value in result["diagnostics"].items():
                if isinstance(value, Real):
                    diagnostics[name] += value
            if index < trace_limit:
                traces.append({"document_index0": index, "native_v1_trace": result["trace"],
                               "shared_predictions": converted})
        gold = [common_gold(doc, self.common_vocabulary) for doc in original]
        seconds, steps = perf_counter() - started, sum(map(len, predictions))
        return {**evaluation_summary(gold, predictions), "native_v1_metrics": retrieval_metrics(native_gold, native),
                "predictions": predictions, "gold": gold, "traces": traces, "documents": len(docs),
                "steps": steps, "counters": dict(counters), "diagnostics": dict(diagnostics),
                "generation_seconds": seconds, "seconds_per_1000_tokens": seconds * 1000 / max(1, steps),
                "shares": self.common_vocabulary.shares(original),
                "documents_without_eos_rate": counters["documents_without_eos"] / len(docs),
                "counter_semantics": dict(TERMINATION_COUNTER_SEMANTICS),
                "not_applicable_counters": ["premature_eos", "missing_eos", "stack_overflow"],
                "native_v1_counters": dict(native_counters),
                "native_v1_counter_semantics": {
                    "premature_eos": "Native v1 EOS emitted while Valency.gold_ready is false; not the v2 soft-coverage criterion",
                    "missing_eos": "Native v1 runs whose final prediction is not EOS; not v2 clause-limit crossings"},
                "deviations": ["Shared v2 labels: v1 NONE/OTHER IDs remapped; slot255 remains unknown to v1",
                               "Shared b derived from predicted surface; native pre-token b metrics retained separately",
                               "Native v1 EOS counters are namespaced separately, not paired with v2 clause/coverage counters",
                               "v1 autonomous budget is fixed32, not the v2 max_steps value"]}

    def fingerprint(self):
        self._require_fit()
        from scripts.run_v1_spec_baseline import frozen_fingerprint
        return fingerprint(frozen_fingerprint(self.decoder))


def flatten_numeric(value, prefix=""):
    result = {}
    if isinstance(value, dict):
        for key, child in value.items():
            result.update(flatten_numeric(child, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, (list, tuple, np.ndarray)):
        for index, child in enumerate(value):
            result.update(flatten_numeric(child, f"{prefix}[{index}]"))
    elif isinstance(value, (Real, np.bool_)):
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite metric: {prefix}")
        result[prefix] = float(value)
    return result


def aggregate_seeds(records, seeds=SEEDS, bootstrap_n=10000, bootstrap_seed=2025):
    """Paired seed resampling, not v1's hardcoded 42/43/44 and not token bootstrap."""
    seeds = tuple(seeds)
    if (not seeds or len(set(seeds)) != len(seeds) or set(records) != set(seeds)
            or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds)):
        raise ValueError("Records must contain exactly the distinct requested nonnegative integer seeds")
    if (isinstance(bootstrap_n, bool) or not isinstance(bootstrap_n, int) or bootstrap_n < 1
            or isinstance(bootstrap_seed, bool) or not isinstance(bootstrap_seed, int) or bootstrap_seed < 0):
        raise ValueError("Invalid bootstrap budget/seed")
    if any(not isinstance(name, str) or not name for name in records[seeds[0]]):
        raise ValueError("Metric names must be nonempty strings")
    names = sorted(records[seeds[0]])
    if not names or any(set(records[s]) != set(names) for s in seeds):
        raise ValueError("All seeds must contain the same nonempty set of metric names")
    for seed in seeds:
        for name, value in records[seed].items():
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"Invalid metric {name} for seed {seed}")
    indices = np.random.default_rng(bootstrap_seed).integers(0, len(seeds), (bootstrap_n, len(seeds)))
    statistics = {}
    for name in names:
        values = np.asarray([records[s][name] for s in seeds], dtype=float)
        means = values[indices].mean(axis=1)
        statistics[name] = {"mean": float(values.mean()),
                            "std": float(values.std(ddof=1)) if len(seeds) > 1 else None,
                            "ci95": np.percentile(means, [2.5, 97.5]).tolist(),
                            "by_seed": {str(s): float(v) for s, v in zip(seeds, values)}}
    return {"metrics": statistics, "seeds": list(seeds), "bootstrap_n": bootstrap_n,
            "bootstrap_seed": bootstrap_seed, "bootstrap_unit": "matched experiment seed",
            "inferential": len(seeds) >= 3}


def paired_comparison(left, right, seeds=SEEDS, bootstrap_n=10000, bootstrap_seed=2025):
    """Exactly matched seeds only; an unmatched run is not an independent control."""
    if set(left) != set(right) or set(left) != set(seeds):
        raise ValueError("Matched comparisons require the same complete seed set")
    deltas = {}
    for seed in seeds:
        if set(left[seed]) != set(right[seed]):
            raise ValueError("Matched comparison metric sets differ")
        deltas[seed] = {name: left[seed][name] - right[seed][name] for name in left[seed]}
    return aggregate_seeds(deltas, seeds, bootstrap_n, bootstrap_seed)


def compact_evaluation(result, trace_limit=5):
    """Drop huge prediction arrays, retaining their SHA, full scalar metrics and traces."""
    if "predictions" not in result or "gold" not in result:
        raise ValueError("Model.evaluate must publish full predictions and gold")
    # Accept the shared flat API and the initial nested-metrics API without
    # dropping any diagnostic. Conflicting copies are a contract violation.
    if "metrics" in result:
        nested = result["metrics"]
        for name in nested:
            if name in result and result[name] != nested[name]:
                raise ValueError(f"Conflicting flat/nested metric: {name}")
        result = {**result, **nested}
        result.pop("metrics")
    gold, predicted = result["gold"], result["predictions"]
    expected = evaluation_summary(gold, predicted)
    for key in (f"Acc_{field}" for field in FIELDS):
        if key not in result or not np.isclose(result[key], expected[key], atol=1e-12, rtol=0):
            raise ValueError(f"Model metric disagrees with full-row scoring: {key}")
    compact = {key: value for key, value in result.items() if key not in {"predictions", "gold", "traces"}}
    compact.update(expected)
    compact["predictions_sha256"] = fingerprint(predicted)
    compact["gold_sha256"] = fingerprint(gold)
    compact["gold_rows_including_EOS"] = sum(map(len, gold))
    compact["prediction_rows"] = sum(map(len, predicted))
    compact["traces"] = list(result.get("traces", []))[:trace_limit]
    for name in ("counters", "diagnostics"):
        if not isinstance(compact.get(name), dict):
            raise ValueError(f"Missing {name} mapping")
    steps = compact.get("steps", compact["prediction_rows"])
    per_document = {"early_eos", "premature_eos", "missing_eos", "documents_without_eos", "budget_exhausted"}
    not_applicable = set(compact.get("not_applicable_counters", []))
    compact["rates"], compact["rate_denominators"], compact["rate_definitions"] = {}, {}, {}
    for name, value in compact["counters"].items():
        if not isinstance(value, Real) or name in not_applicable:
            continue
        denominator = len(gold) if name in per_document else steps
        # v2 missing_eos counts clause-limit crossings, possibly several per doc.
        rate_name = "clause_limit_events_per_document" if name == "missing_eos" else f"{name}_rate"
        compact["rates"][rate_name] = value / max(1, denominator)
        compact["rate_denominators"][name] = denominator
        if name == "missing_eos":
            compact["rate_definitions"][rate_name] = "v2 clause-limit crossings per document; not unfinished documents"
    # Derive completion from actual final predictions, never from clause events
    # (nor from the mere presence of an early teacher-forced EOS).
    unfinished = sum(not rows or rows[-1][0] != "EOS" for rows in predicted)
    completion_rate = unfinished / max(1, len(gold))
    compact["documents_without_eos_rate"] = completion_rate
    compact["rates"]["documents_without_eos_rate"] = completion_rate
    compact["rate_denominators"]["documents_without_eos"] = len(gold)
    compact["rate_definitions"]["documents_without_eos_rate"] = TERMINATION_COUNTER_SEMANTICS["documents_without_eos"]
    if "missing_eos_rate" in compact:
        compact["missing_eos_rate"] = completion_rate
        compact["rates"]["missing_eos_rate"] = completion_rate
        compact["rate_definitions"]["missing_eos_rate"] = "Compatibility alias of documents_without_eos_rate, not clause-limit events"
    # The core uses sparse Counters; retain its explicit step rates without
    # fabricating omitted raw zero counters. Native v1 counters stay namespaced.
    for name in ("a_empty_fallback_rate", "stack_overflow_rate"):
        if name in compact and name not in compact["rates"]:
            compact["rates"][name] = compact[name]
    return compact


def summarize(records, seeds=SEEDS):
    groups = defaultdict(dict)
    for record in records:
        if record.get("status", "complete") != "complete":
            continue
        key = (record["condition"], *(record.get(k) for k in REGIME_FIELDS))
        if record["seed"] in groups[key]:
            raise ValueError(f"Duplicate experiment cell: {key}, seed {record['seed']}")
        groups[key][record["seed"]] = record
    summaries = []
    for key, rows in groups.items():
        group = dict(zip(("condition", *REGIME_FIELDS), key))
        values = {seed: flatten_numeric({k: v for k, v in row["evaluation"].items()
                                        if k not in {"traces", "predictions", "gold"}}) for seed, row in rows.items()}
        names = set.intersection(*(set(v) for v in values.values()))
        missing = {name: [s for s in seeds if name not in values.get(s, {})]
                   for name in set.union(*(set(v) for v in values.values()))
                   if any(name not in values.get(s, {}) for s in seeds)}
        summary = {**group, "present_seeds": sorted(rows), "missing_metrics_by_seed": missing}
        if set(rows) != set(seeds) or not names:
            summary.update(status="not_evaluated", reason="Incomplete matched seed set or no common metrics")
        else:
            summary.update(status="complete", statistics=aggregate_seeds(
                {s: {name: values[s][name] for name in names} for s in seeds}, seeds))
        summaries.append(summary)
    comparisons = []
    lookup = {tuple(s.get(k) for k in ("condition", *REGIME_FIELDS)): s for s in summaries}
    for full in summaries:
        if full["condition"] != "full":
            continue
        for condition in CONDITIONS[1:]:
            key = (condition, *(full.get(k) for k in REGIME_FIELDS))
            other = lookup.get(key)
            row = {k: full.get(k) for k in REGIME_FIELDS}
            row.update(left="full", right=condition, direction="full minus control")
            if not other or full["status"] != "complete" or other["status"] != "complete":
                row.update(status="not_evaluated", reason="Missing matched condition or seed(s)")
            else:
                left_stats, right_stats = full["statistics"]["metrics"], other["statistics"]["metrics"]
                names = set(left_stats) & set(right_stats)
                left = {s: {k: left_stats[k]["by_seed"][str(s)] for k in names} for s in seeds}
                right = {s: {k: right_stats[k]["by_seed"][str(s)] for k in names} for s in seeds}
                row.update(status="complete", statistics=paired_comparison(left, right, seeds))
            comparisons.append(row)
    return summaries, comparisons


@dataclass(frozen=True)
class Fixture:
    name: str
    documents: tuple
    target_closures: tuple = ()
    limitation: str = ""

    def report(self):
        return {"construction": self.name, "variants": ["base", "equivalent", "different"],
                "tokens": [[asdict(t) for t in doc] for doc in self.documents],
                "target_closures": self.target_closures, "known_limitation": self.limitation,
                "pair_labels": {"base/equivalent": "equivalent_core_proposition",
                                "base/different": "different_core_proposition"},
                "annotation_source": "explicit local regression fixtures, not independently validated corpus",
                "acceptance_eligible": False}


def construction_fixtures():
    """Annotated English, no parser. Heads are one-based, sentence-local UD heads."""
    from .state import Token

    def doc(rows):
        return tuple(Token(*row) for row in rows)

    # text, lemma, UPOS, dependency, head, GOLD role, optional XPOS.
    base = {
        "C1": doc([("The", "the", "DET", "det", 2, "SUBJ"),
                   ("dog", "dog", "NOUN", "nsubj", 3, "SUBJ"),
                   ("barked", "bark", "VERB", "root", 0, "PRED"),
                   (".", ".", "PUNCT", "punct", 3, "BOUNDARY")]),
        "C2": doc([("The", "the", "DET", "det", 2, "SUBJ"),
                   ("dog", "dog", "NOUN", "nsubj", 3, "SUBJ"),
                   ("bit", "bite", "VERB", "root", 0, "PRED"),
                   ("the", "the", "DET", "det", 5, "OBJ"),
                   ("man", "man", "NOUN", "obj", 3, "OBJ"),
                   (".", ".", "PUNCT", "punct", 3, "BOUNDARY")]),
        "C3": doc([("She", "she", "PRON", "nsubj", 2, "SUBJ"),
                   ("gave", "give", "VERB", "root", 0, "PRED"),
                   ("him", "he", "PRON", "iobj", 2, "IOBJ"),
                   ("the", "the", "DET", "det", 5, "OBJ"),
                   ("book", "book", "NOUN", "obj", 2, "OBJ"),
                   (".", ".", "PUNCT", "punct", 2, "BOUNDARY")]),
        "C4": doc([("The", "the", "DET", "det", 2, "SUBJ"),
                   ("dog", "dog", "NOUN", "nsubj", 5, "SUBJ"),
                   ("that", "that", "PRON", "nsubj", 4, "SUBJ", "WDT"),
                   ("barked", "bark", "VERB", "acl:relcl", 2, "PRED"),
                   ("slept", "sleep", "VERB", "root", 0, "PRED"),
                   (".", ".", "PUNCT", "punct", 5, "BOUNDARY")]),
        "C5": doc([("The", "the", "DET", "det", 2, "SUBJ"),
                   ("dog", "dog", "NOUN", "nsubj", 12, "SUBJ"),
                   ("that", "that", "PRON", "nsubj", 4, "SUBJ", "WDT"),
                   ("chased", "chase", "VERB", "acl:relcl", 2, "PRED"),
                   ("the", "the", "DET", "det", 6, "OBJ"),
                   ("cat", "cat", "NOUN", "obj", 4, "OBJ"),
                   ("that", "that", "PRON", "nsubj", 8, "SUBJ", "WDT"),
                   ("bit", "bite", "VERB", "acl:relcl", 6, "PRED"),
                   ("the", "the", "DET", "det", 10, "OBJ"),
                   ("man", "man", "NOUN", "obj", 8, "OBJ"),
                   ("yesterday", "yesterday", "ADV", "advmod", 8, "MOD"),
                   ("barked", "bark", "VERB", "root", 0, "PRED"),
                   (".", ".", "PUNCT", "punct", 12, "BOUNDARY")]),
        "C6": doc([("The", "the", "DET", "det", 2, "SUBJ"),
                   ("man", "man", "NOUN", "nsubj", 6, "SUBJ"),
                   ("the", "the", "DET", "det", 4, "SUBJ"),
                   ("dog", "dog", "NOUN", "nsubj", 5, "SUBJ"),
                   ("bit", "bite", "VERB", "acl:relcl", 2, "PRED"),
                   ("left", "leave", "VERB", "root", 0, "PRED"),
                   (".", ".", "PUNCT", "punct", 6, "BOUNDARY")]),
        "C7": doc([("She", "she", "PRON", "nsubj", 4, "SUBJ"),
                   ("did", "do", "AUX", "aux", 4, "PRED"),
                   ("not", "not", "PART", "advmod", 4, "NEG"),
                   ("sing", "sing", "VERB", "root", 0, "PRED"),
                   (".", ".", "PUNCT", "punct", 4, "BOUNDARY")]),
        "C8": doc([("Only", "only", "ADV", "advmod", 2, "MOD"),
                   ("she", "she", "PRON", "nsubj", 3, "SUBJ"),
                   ("sings", "sing", "VERB", "root", 0, "PRED"),
                   (".", ".", "PUNCT", "punct", 3, "BOUNDARY")]),
        "C9": doc([("She", "she", "PRON", "nsubj", 5, "SUBJ"),
                   (",", ",", "PUNCT", "punct", 5, "MOD"),
                   ("however", "however", "ADV", "advmod", 5, "MOD"),
                   (",", ",", "PUNCT", "punct", 5, "MOD"),
                   ("sings", "sing", "VERB", "root", 0, "PRED"),
                   (".", ".", "PUNCT", "punct", 5, "BOUNDARY")]),
        "C10": doc([("She", "she", "PRON", "nsubj", 2, "SUBJ"),
                    ("sang", "sing", "VERB", "root", 0, "PRED"),
                    (".", ".", "PUNCT", "punct", 2, "BOUNDARY"),
                    ("He", "he", "PRON", "nsubj", 2, "SUBJ"),
                    ("left", "leave", "VERB", "root", 0, "PRED"),
                    (".", ".", "PUNCT", "punct", 2, "BOUNDARY")]),
    }
    differences = {"C1": (2, "slept", "sleep"), "C2": (4, "cat", "cat"),
                   "C3": (2, "her", "she"), "C4": (3, "growled", "growl"),
                   "C5": (7, "saw", "see"), "C6": (5, "stayed", "stay"),
                   "C7": (3, "dance", "dance"), "C8": (2, "dances", "dance"),
                   "C9": (4, "dances", "dance"), "C10": (4, "stayed", "stay")}
    limitations = {
        "C3": "Manual PRED+NP may choose OBJ rather than IOBJ; gold iobj is not a decoding cue",
        "C4": "Relative closure is a target annotation only; no dependency-derived POP at inference",
        "C5": "Two closures before the outer predicate may exceed a one-action-per-token controller",
        "C6": "Cue-free object relative has no COMP marker; no synthetic PUSH is inserted",
        "C8": "Core-proposition equivalence ignores focus/prosodic differences",
        "C9": "Commas must never count as hard boundaries",
        "C10": "Sentence-local heads intentionally restart in the second sentence",
    }
    closures = {"C4": ((4, 1),), "C5": ((11, 2),), "C6": ((5, 1),)}
    result = {}
    for name, original in base.items():
        equivalent = (*original[:-1], replace(original[-1], text="!", lemma="!"))
        changed = list(original)
        position, text, lemma = differences[name]
        changed[position] = replace(changed[position], text=text, lemma=lemma)
        result[name] = Fixture(name, (original, equivalent, tuple(changed)),
                               closures.get(name, ()), limitations.get(name, ""))
    return result


def implicit_closure_probe():
    """Separate no-comma relative-clause probe for the live POP controller.

    The fixture deliberately duplicates C4's base sentence so its target POP
    can be reported independently from the broader C1-C10 acceptance set.
    """
    from .learning import gold_actions

    document = construction_fixtures()["C4"].documents[0]
    actions = gold_actions(document)
    closures = tuple(i for i, action in enumerate(actions) if action == "POP")
    if not closures:
        raise AssertionError("No-comma probe must contain a gold POP target")
    return {
        "name": "I1_no_comma_relative_closure",
        "document": document,
        "gold_actions": tuple(actions),
        "target_closures": tuple((position, 1) for position in closures),
        "commas_before_closure": tuple(
            position for position, token in enumerate(document)
            if token.text == "," and any(position < closure for closure in closures)),
        "action_report": actions.report,
        "acceptance_eligible": False,
    }


def manual_fixture_traces(seed=1, state_factory=None):
    """Replay the LIVE manual controller without passing any gold role/action/head."""
    from .state import State, FixedVectors, Vocabulary, EOS_TOKEN
    from .learning import Automaton
    fixtures = construction_fixtures()
    if state_factory is None:
        config = replace(Config.load(), seed=seed, automaton="manual", index_backend="exact")
        vocabulary = Vocabulary([list(doc) for fixture in fixtures.values() for doc in fixture.documents])
        vectors = FixedVectors(vocabulary, config)
        automaton = Automaton(vectors, config)
        state_factory = lambda: State(vectors, automaton, config)
    traces, blockers = [], []
    for name, fixture in fixtures.items():
        for variant, document in zip(("base", "equivalent", "different"), fixture.documents):
            state, rows = state_factory(), []
            for position, token in enumerate((*document, EOS_TOKEN)):
                # Hide test annotations even from the manual state implementation.
                observed = replace(token, role="MOD", head=0, deprel="dep") if token.text != "EOS" else EOS_TOKEN
                before = {"state": state.r, "depth": state.p, "key_norm": float(np.linalg.norm(state.key()))}
                update = state.advance(observed)
                rows.append({"position": position, "word": token.text, "gold_role_target": token.role,
                             "before": before, "after": {"state": state.r, "depth": state.p},
                             "action": update.get("action", state.last_action),
                             "counters": dict(state.counters)})
            trace = {"construction": name, "variant": variant, "trace": rows,
                     "target_closures": fixture.target_closures,
                     "known_limitation": fixture.limitation, "acceptance_eligible": False}
            # Only the universal basic content transitions block trained runs.
            targets = ((1, "SUBJ"), (2, "PRED")) if name == "C1" else (
                      ((1, "SUBJ"), (2, "PRED"), (4, "OBJ")) if name == "C2" else ())
            failed = [{"position": pos, "expected": role, "actual": rows[pos]["after"]["state"]}
                      for pos, role in targets if rows[pos]["after"]["state"] != role]
            trace["basic_transition_failures"] = failed
            if failed:
                blockers.append({"construction": name, "variant": variant, "failures": failed})
            traces.append(trace)
    return {"status": "failed" if blockers else "complete", "basic_transitions_pass": not blockers,
            "blockers": blockers, "traces": traces, "fixtures_sha256": fingerprint(
                {name: fixture.report() for name, fixture in fixtures.items()}),
            "scope": "manual mechanical regression, not retrieval/acceptance corpus",
            "acceptance_eligible": False}


def acceptance_report(records, manual_report=None, evidence=None, seeds=SEEDS):
    """Assess measured held-out section-17 evidence, never infer acceptance from a smoke.

    External evidence schema: kind='held_out_annotated_constructions', independent
    true, source_sha256, split_disjoint true, and pair_tests (calibrated on dev,
    >=200 equivalent/different pairs in EACH dev/test split, tau_eq/tau_diff,
    measured test_metrics). Construction records must use dataset='acceptance_corpus'.
    This callable is also useful when a later, separately authorized corpus arrives.
    The cache-only CLI cannot manufacture such evidence from 30 local fixtures.
    """
    reasons, checks = [], []
    if tuple(seeds) != SEEDS:
        reasons.append("Section17 requires seeds1,2,3")
    if not manual_report or not manual_report.get("basic_transitions_pass"):
        reasons.append("C1/C2 live manual basic-transition blocker not passed")
    if not evidence or (evidence.get("kind") != "held_out_annotated_constructions"
                        or not evidence.get("independent") or not evidence.get("split_disjoint")
                        or not evidence.get("source_sha256")):
        reasons.append("Independent, disjoint, annotated acceptance corpus/pair manifest absent; fixtures are insufficient")
    eligible = [r for r in records if r.get("dataset") == "acceptance_corpus"]
    if not eligible:
        reasons.append("No acceptance-corpus evaluations")
    summaries, comparisons = summarize(eligible, seeds) if eligible else ([], [])
    missing_conditions = sorted(set(CONDITIONS) - {r["condition"] for r in eligible})
    if missing_conditions:
        reasons.append("Missing acceptance conditions: " + ",".join(missing_conditions))
    pair_tests = (evidence or {}).get("pair_tests", [])
    if not pair_tests:
        reasons.append("No held-out minimal-pair calibration/test experiment")
    for pair in pair_tests:
        complete = (pair.get("calibration_split") == "dev" and pair.get("test_split") == "test"
                    and pair.get("seed") in seeds and all(pair.get(k, 0) >= 200 for k in
                         ("dev_eq_pairs", "dev_diff_pairs", "test_eq_pairs", "test_diff_pairs")))
        metrics = pair.get("test_metrics", {})
        accuracy = (all(metrics.get(f"Acc_{f}", -1) >= threshold for f, threshold in
                        (("w", .35), ("r", .55), ("c", .30), ("b", .80)))
                    or metrics.get("Acc_joint", -1) >= .08)
        checks.append({"criterion": "minimal_pairs", "seed": pair.get("seed"),
                       "status": "not_evaluated" if not complete else "passed" if
                       pair.get("tau_eq", float("inf")) < pair.get("tau_diff", -float("inf")) and accuracy else "failed"})
    if pair_tests and set(p.get("seed") for p in pair_tests) != set(seeds):
        reasons.append("Minimal-pair evidence lacks complete matched seeds")
    pair_groups = defaultdict(dict)
    for pair in pair_tests:
        regime = tuple(pair.get(k) for k in REGIME_FIELDS[2:])
        seed = pair.get("seed")
        if seed in pair_groups[regime]:
            reasons.append("Duplicate minimal-pair seed/regime")
        pair_groups[regime][seed] = pair
    for regime, rows in pair_groups.items():
        required = {f"Acc_{field}" for field in FIELDS}
        complete = set(rows) == set(seeds) and all(
            required.issubset(r.get("test_metrics", {})) and "tau_eq" in r and "tau_diff" in r
            for r in rows.values())
        if not complete:
            checks.append({"criterion": "minimal_pairs_bootstrap", "regime": regime,
                           "status": "not_evaluated"})
            continue
        values = {s: {**{k: rows[s]["test_metrics"][k] for k in required},
                      "threshold_gap": rows[s]["tau_diff"] - rows[s]["tau_eq"]} for s in seeds}
        stats = aggregate_seeds(values, seeds)
        measured = stats["metrics"]
        accuracy = (all(measured[f"Acc_{field}"]["ci95"][0] >= threshold for field, threshold in
                        (("w", .35), ("r", .55), ("c", .30), ("b", .80)))
                    or measured["Acc_joint"]["ci95"][0] >= .08)
        checks.append({"criterion": "minimal_pairs_bootstrap", "regime": regime,
                       "status": "passed" if measured["threshold_gap"]["ci95"][0] > 0 and accuracy else "failed",
                       "statistics": stats})
    full = [s for s in summaries if s["condition"] == "full" and s["status"] == "complete"]
    seen_constructions = {s["construction"] for s in full}
    if set(CONSTRUCTIONS) - seen_constructions:
        reasons.append("Incomplete C1-C10 matched full evaluations")
    lookup = {(s["condition"], *(s.get(k) for k in REGIME_FIELDS)): s for s in summaries}
    matched = {(c["right"], *(c.get(k) for k in REGIME_FIELDS)): c for c in comparisons}
    for row in full:
        construction = row["construction"]
        for control in ("B4", "B5", "B6"):
            key = (control, *(row.get(k) for k in REGIME_FIELDS))
            other, comparison = lookup.get(key), matched.get(key)
            check = {"criterion": "nested_improvement" if construction in {"C3", "C4", "C5", "C6"}
                     else "basic_nondegradation", "construction": construction, "control": control,
                     "regime": {k: row.get(k) for k in REGIME_FIELDS}}
            if not other or other["status"] != "complete" or not comparison or comparison["status"] != "complete":
                check["status"] = "not_evaluated"
            else:
                a, b = row["statistics"]["metrics"], other["statistics"]["metrics"]
                delta = comparison["statistics"]["metrics"]
                required = ({"Acc_joint"} if construction in {"C3", "C4", "C5", "C6"}
                            else {f"Acc_{field}" for field in FIELDS})
                if not required.issubset(delta) or not required.issubset(a) or not required.issubset(b):
                    check.update(status="not_evaluated", reason="Required accuracy fields missing")
                else:
                    if construction in {"C3", "C4", "C5", "C6"}:
                        passed = (delta["Acc_joint"]["ci95"][0] > 0 and
                                  a["Acc_joint"]["ci95"][0] > b["Acc_joint"]["ci95"][1])
                    else:
                        passed = all(delta[f"Acc_{field}"]["ci95"][0] >= -.01 for field in FIELDS)
                    check.update(status="passed" if passed else "failed",
                                 delta_joint_ci95=delta["Acc_joint"]["ci95"])
            checks.append(check)
        key = ("B6", *(row.get(k) for k in REGIME_FIELDS))
        comparison = matched.get(key, {})
        metrics = comparison.get("statistics", {}).get("metrics", {})
        fallback = metrics.get("rates.a_empty_fallback_rate")
        checks.append({"criterion": "fallback_not_above_v1", "construction": construction,
                       "status": "not_evaluated" if fallback is None else
                       "passed" if fallback["ci95"][1] <= 0 else "failed"})
        if construction in {"C4", "C5"}:
            overflow = row["statistics"]["metrics"].get("rates.stack_overflow_rate")
            checks.append({"criterion": "stack_overflow_below_1pct", "construction": construction,
                           "status": "not_evaluated" if overflow is None else
                           "passed" if max(overflow["by_seed"].values()) < .01 else "failed"})
    index_tests = (evidence or {}).get("index_tests", [])
    if not index_tests:
        reasons.append("Measured held-out recall@32 evidence absent")
    elif set(index.get("seed") for index in index_tests) != set(seeds):
        reasons.append("Index recall evidence lacks complete matched seeds")
    for index in index_tests:
        measured = index.get("recall_at_32")
        checks.append({"criterion": "recall_at_32", "seed": index.get("seed"),
                       "status": "not_evaluated" if measured is None or index.get("split") != "dev" else
                       "passed" if measured >= .98 else "failed"})
    # Even a complete small subsection cannot stand in for the crossed matrix.
    expected_regimes = {(a, m, c, b, p, s) for a in ("manual", "trained") for m in MODES
                        for c in (False, True) for b in (False, True) for p in NOISES for s in seeds}
    for condition in CONDITIONS:
        for construction in CONSTRUCTIONS:
            available = {(r.get("automaton"), r.get("mode"), r.get("oracle_concept"),
                          r.get("oracle_boundary"), r.get("p_noise"), r.get("seed"))
                         for r in eligible if r["condition"] == condition and r.get("construction") == construction
                         and r.get("status", "complete") == "complete"}
            if available != expected_regimes:
                reasons.append(f"Incomplete regime coverage: {condition}/{construction}")
    missing = any(c["status"] == "not_evaluated" for c in checks)
    failed = any(c["status"] == "failed" for c in checks)
    status = "not_evaluated" if reasons or missing else "failed" if failed else "passed"
    return {"status": status, "checks": checks, "missing_evidence": reasons,
            "observed_failures": [c for c in checks if c["status"] == "failed"],
            "threshold_sources": {"new_conditions": "docs/Ziwagov2_text.md section17.3",
                                  "inherited_accuracy": "scripts/run_v1_spec_baseline.py:checkpoint_criterion"},
            "bootstrap_n": 10000, "bootstrap_seed": 2025,
            "rollback": "A3/A4 are candidates after measured failure; never silently selected by this runner",
            "fixture_results_are_acceptance": False, "test_used_for_tuning": False}

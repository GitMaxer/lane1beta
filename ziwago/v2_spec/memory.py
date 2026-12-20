"""Frozen train-only E/S banks and deterministic residual NumPy IVFPQ (§15).

The ANN index is built even for A8, but cannot serve inference before an
independent-key dev recall@32 gate passes. E still runs on EVERY pointer step.
No FAISS, pickle, online consolidation, or neighbor cache is used.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from types import MappingProxyType

import numpy as np

from .state import Token


@dataclass(frozen=True)
class Record:
    token: Token
    role: str
    concept: int
    boundary: str
    state: str = "START"
    depth: int = 0
    action: str = "SWAP"
    document: int = 0
    position: int = 0


@dataclass(frozen=True)
class Retrieval:
    indices: np.ndarray
    similarities: np.ndarray
    probabilities: tuple
    prediction: tuple
    tokens: dict
    route: str
    node: int | None
    entropy: float | None
    agreement: float | None
    p_e: tuple
    p_s: tuple | None


@dataclass(frozen=True)
class EpisodicBank:
    keys: np.ndarray
    records: tuple


@dataclass(frozen=True)
class SemanticNode:
    prototype: np.ndarray
    count: int
    first_record: int
    field_counts: tuple


@dataclass(frozen=True)
class SemanticBank:
    prototypes: np.ndarray
    counts: np.ndarray
    first_records: np.ndarray
    record_nodes: np.ndarray
    nodes: tuple
    graph: tuple


_MEMORY_CONFIG = (
    "seed", "d_z", "gamma", "k_mem", "shortlist", "nprobe", "pq_m", "pq_bits",
    "index_iterations", "index_chunk_size", "index_backend", "recall_min",
    "tau_merge", "tv_merge", "n_rare", "theta_h", "theta_agree", "lambda_r",
    "laplace", "semantic_enabled",
)


def _readonly(value, dtype=None):
    result = np.array(value, dtype=dtype, copy=True, order="C")
    result.setflags(write=False)
    return result


def _normalize(value, *, matrix=False):
    """Scale first so even finite 1e308/subnormal keys normalize safely."""
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "fiu":
            raise ValueError("Keys must contain real numbers")
        array = np.array(raw, dtype=np.float64, copy=True, order="C")
    except (TypeError, OverflowError) as error:
        raise ValueError("Keys must contain real numbers") from error
    expected = array.ndim == 2 and array.shape[1:] == (128,) if matrix else array.shape == (128,)
    if not expected or (matrix and not len(array)) or not np.isfinite(array).all():
        raise ValueError("Expected nonempty finite N x 128 keys" if matrix else "Expected a finite 128-vector key")
    scale = np.max(np.abs(array), axis=-1, keepdims=True)
    np.divide(array, scale, out=array, where=scale != 0)
    lengths = np.linalg.norm(array, axis=-1, keepdims=True)
    np.divide(array, lengths, out=array, where=lengths != 0)
    array[array == 0] = 0.0  # canonical positive zero for grouping/checksums
    return array


def _fields(record):
    return record.token.text, record.role, record.concept, record.boundary


def _records(records):
    result = []
    for record in records:
        if not isinstance(record, Record) or not isinstance(record.token, Token):
            raise ValueError("Memory records must be Record instances containing Token")
        token = record.token
        if not all(isinstance(v, str) for v in (
                token.text, token.lemma, token.upos, token.deprel, token.role, token.xpos,
                record.role, record.boundary, record.state, record.action)):
            raise ValueError("Token and record labels must be strings")
        integers = (token.head, record.concept, record.depth, record.document, record.position)
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 0
               for v in integers):
            raise ValueError("Record indices/concept/depth and token head must be nonnegative integers")
        # Own immutable copies, and use Python scalars in JSON metadata.
        copied = Token(token.text, token.lemma, token.upos, token.deprel,
                       int(token.head), token.role, token.xpos)
        result.append(Record(copied, record.role, int(record.concept), record.boundary,
                             record.state, int(record.depth), record.action,
                             int(record.document), int(record.position)))
    if not result:
        raise ValueError("Memory requires at least one train record")
    return tuple(result)


def _assign(points, centers, chunk):
    """L2 assignment: at most chunk x centers distances, never N x N x d."""
    labels = np.empty(len(points), dtype=np.int64)
    center_norms = np.einsum("ij,ij->i", centers, centers)
    for start in range(0, len(points), chunk):
        block = points[start:start + chunk]
        distances = block @ centers.T
        distances *= -2
        distances += center_norms
        distances += np.einsum("ij,ij->i", block, block)[:, None]
        labels[start:start + len(block)] = np.argmin(distances, axis=1)
    return labels


def _lloyd(points, count, rng, iterations, chunk):
    centers = points[rng.choice(len(points), size=count, replace=False)].copy()
    for _ in range(iterations):
        labels = _assign(points, centers, chunk)
        sums = np.zeros_like(centers)
        np.add.at(sums, labels, points)
        counts = np.bincount(labels, minlength=count)
        live = counts != 0
        centers[live] = sums[live] / counts[live, None]
        # Empty centroids retain their previous value: no record/codeword drops.
    return centers, _assign(points, centers, chunk)


@dataclass(frozen=True)
class IVFPQ:
    coarse_centroids: np.ndarray
    assignments: np.ndarray
    codebooks: np.ndarray
    codes: np.ndarray
    list_offsets: np.ndarray
    list_ids: np.ndarray

    @classmethod
    def fit(cls, keys, config):
        n, dimension = keys.shape
        nlist = math.isqrt(n)
        nlist += int(nlist * nlist != n)
        rng = np.random.default_rng(config.seed)
        coarse, assignments = _lloyd(keys, nlist, rng, config.index_iterations,
                                     config.index_chunk_size)
        residuals = keys - coarse[assignments]
        live_words = min(1 << config.pq_bits, n)
        width = dimension // config.pq_m
        books = np.empty((config.pq_m, live_words, width), dtype=np.float64)
        codes = np.empty((n, config.pq_m), dtype=np.uint8)
        for part in range(config.pq_m):
            subspace = residuals[:, part * width:(part + 1) * width]
            books[part], labels = _lloyd(subspace, live_words, rng,
                                         config.index_iterations, config.index_chunk_size)
            codes[:, part] = labels.astype(np.uint8)
        offsets = np.concatenate(([0], np.cumsum(np.bincount(assignments, minlength=nlist))))
        ids = np.argsort(assignments, kind="stable")
        return cls(*(_readonly(a) for a in (coarse, assignments, books, codes, offsets, ids)))

    def search(self, keys, query, k, config):
        # IVF and residual ADC use squared L2; final ranking is exact cosine.
        delta = self.coarse_centroids - query
        distances = np.einsum("ij,ij->i", delta, delta)
        lists = np.lexsort((np.arange(len(distances)), distances))[:config.nprobe]
        chunks, approximate = [], []
        width = query.size // config.pq_m
        for centroid in lists:
            ids = self.list_ids[self.list_offsets[centroid]:self.list_offsets[centroid + 1]]
            if not len(ids):
                continue
            residual_query = query - self.coarse_centroids[centroid]
            score = np.zeros(len(ids), dtype=np.float64)
            for part in range(config.pq_m):
                subquery = residual_query[part * width:(part + 1) * width]
                difference = self.codebooks[part] - subquery
                table = np.einsum("ij,ij->i", difference, difference)
                score += table[self.codes[ids, part]]
            chunks.append(ids)
            approximate.append(score)
        candidates = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)
        adc = np.concatenate(approximate) if approximate else np.empty(0, dtype=np.float64)
        shortlist = candidates[np.lexsort((candidates, adc))[:config.shortlist]]
        similarities = np.clip(keys[shortlist] @ query, -1.0, 1.0)
        order = np.lexsort((shortlist, -similarities))[:k]
        stats = {"probed_lists": len(lists), "scanned_codes": len(candidates),
                 "shortlist_size": len(shortlist), "requested_neighbors": k,
                 "returned_neighbors": len(order)}
        return _readonly(shortlist[order]), _readonly(similarities[order]), stats


def _graph(records, record_nodes, size):
    edges = [Counter() for _ in range(size)]
    for row in range(len(records) - 1):
        current, following = records[row:row + 2]
        if (current.document == following.document and current.token.text != "EOS"
                and current.boundary != "EOS"):
            edges[int(record_nodes[row])][int(record_nodes[row + 1])] += 1
    return tuple(MappingProxyType(dict(sorted(edge.items()))) for edge in edges)


def _tv(left, right, left_n, right_n, vocabulary_size, alpha):
    """TV of full-vocabulary Laplace fields, evaluated using sparse counts."""
    support = left.keys() | right.keys()
    den_left, den_right = left_n + alpha * vocabulary_size, right_n + alpha * vocabulary_size
    distance = math.fsum(abs((left.get(v, 0) + alpha) / den_left -
                             (right.get(v, 0) + alpha) / den_right) for v in sorted(support))
    distance += (vocabulary_size - len(support)) * abs(alpha / den_left - alpha / den_right)
    return 0.5 * distance


def _semantic(keys, records, vocabulary, config):
    # Exact key+four-field groups may accumulate across documents. Their parent
    # links survive merging, so later duplicates still reach the correct node.
    groups, parents, rows, exact, events = [], [], [], {}, []

    def root(node):
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    def consolidate(end):
        eligible = [i for i, group in enumerate(groups)
                    if parents[i] == i and group["count"] >= config.n_rare]
        if len(eligible) < 2:
            return
        prototypes = np.stack([_normalize(groups[i]["sum"]) for i in eligible])
        for offset, source in enumerate(eligible):
            if not offset:
                continue
            targets = [j for j in range(offset) if parents[eligible[j]] == eligible[j]]
            if not targets:
                continue
            similarities = np.clip(prototypes[targets] @ prototypes[offset], -1.0, 1.0)
            order = np.lexsort((np.array(targets), -similarities))
            for rank in order:
                cosine = float(similarities[rank])
                if cosine < config.tau_merge:
                    break
                target_offset = targets[int(rank)]
                target = eligible[target_offset]
                left, right = groups[source], groups[target]
                tv = [_tv(left["fields"][f], right["fields"][f], left["count"], right["count"],
                          len(vocabulary[f]), config.laplace) for f in (0, 1, 3)]
                if max(tv) >= config.tv_merge:
                    continue
                events.append({"document": records[end].document, "end_record": end,
                               "source_first_record": left["first"], "target_first_record": right["first"],
                               "source_count": left["count"], "target_count": right["count"],
                               "cosine": cosine, "tv_w_r_b": tv})
                right["sum"] += left["sum"]
                right["count"] += left["count"]
                for f in range(4):
                    right["fields"][f].update(left["fields"][f])
                parents[source] = target
                prototypes[target_offset] = _normalize(right["sum"])
                break

    for row, (key, record) in enumerate(zip(keys, records)):
        values = _fields(record)
        identity = key.tobytes(), values
        group_id = exact.get(identity)
        if group_id is None:
            group_id = len(groups)
            exact[identity] = group_id
            parents.append(group_id)
            groups.append({"sum": key.copy(), "count": 1, "first": row,
                           "fields": tuple(Counter({v: 1}) for v in values)})
        else:
            group = groups[root(group_id)]
            group["sum"] += key
            group["count"] += 1
            for field, value in zip(group["fields"], values):
                field[value] += 1
        rows.append(group_id)
        if (row + 1 == len(records) or record.document != records[row + 1].document
                or record.token.text == "EOS" or record.boundary == "EOS"):
            consolidate(row)
    live = [i for i in range(len(groups)) if root(i) == i]
    new_ids = {node: i for i, node in enumerate(live)}
    record_nodes = _readonly([new_ids[root(i)] for i in rows], np.int64)
    prototypes = _readonly([_normalize(groups[i]["sum"]) for i in live])
    counts = _readonly([groups[i]["count"] for i in live], np.int64)
    first = _readonly([groups[i]["first"] for i in live], np.int64)
    nodes = tuple(SemanticNode(prototypes[j], int(counts[j]), int(first[j]),
                              tuple(MappingProxyType(dict(c)) for c in groups[i]["fields"]))
                  for j, i in enumerate(live))
    bank = SemanticBank(prototypes, counts, first, record_nodes, nodes,
                        _graph(records, record_nodes, len(nodes)))
    return bank, {"exact_groups": len(groups), "merges": events}


class Memory:
    def __init__(self, keys, records, config):
        self._configure(config)
        normalized = _normalize(keys, matrix=True)
        self.records = _records(records)
        if len(normalized) != len(self.records):
            raise ValueError("Expected one Record per key row")
        self.keys = _readonly(normalized)
        self.E = EpisodicBank(self.keys, self.records)
        self._lexicon()
        self.S, self._semantic_build = _semantic(self.keys, self.records, self.vocabulary, config)
        self.index = IVFPQ.fit(self.keys, config)
        self._validation = self._unvalidated()
        self._telemetry = Counter()
        self._last_index_search = None

    def _configure(self, config):
        self.config = config
        if config.d_z != 128 or config.pq_m != 16 or config.pq_bits != 8:
            raise ValueError("Memory requires d_z=128, PQ m=16 and bits=8")
        for name in ("k_mem", "shortlist", "nprobe", "index_iterations", "index_chunk_size", "n_rare"):
            value = getattr(config, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if config.shortlist < config.k_mem or config.index_backend not in {"exact", "ivfpq"}:
            raise ValueError("Invalid memory search budget/backend")
        for name, low, high in (("gamma", 0, math.inf), ("laplace", 0, math.inf),
                                ("tau_merge", -1, 1), ("tv_merge", 0, 1),
                                ("theta_h", 0, math.inf), ("theta_agree", -1, 1),
                                ("lambda_r", 0, 1), ("recall_min", 0, 1)):
            value = getattr(config, name)
            if not math.isfinite(value) or not low <= value <= high or (name == "laplace" and value == 0):
                raise ValueError(f"Invalid memory parameter {name}")

    def _lexicon(self):
        vocabularies, ranks, lexical = ({}, {}, {}, {}), ({}, {}, {}, {}), {}
        for row, record in enumerate(self.records):
            for vocabulary, rank, value in zip(vocabularies, ranks, _fields(record)):
                vocabulary.setdefault(value, None)
                rank.setdefault(value, row)
            token = record.token
            lexical.setdefault(token.text, Token(token.text, token.lemma, token.upos, xpos=token.xpos))
        self.vocabulary = tuple(tuple(v) for v in vocabularies)
        self._field_ranks = tuple(MappingProxyType(r) for r in ranks)
        self.tokens = MappingProxyType(lexical)

    @property
    def nodes(self):
        return self.S.nodes

    @property
    def graph(self):
        return self.S.graph

    def _unvalidated(self):
        return {"status": "unvalidated", "passed": False, "recall_at_32": None,
                "threshold": float(self.config.recall_min), "queries": 0,
                "neighbors": min(32, len(self.records)), "hits": [],
                "independent_queries": 0, "shared_train_queries": 0,
                "validation_sha256": None, "reason": "held_out_validation_required"}

    @property
    def effective_backend(self):
        if self.config.index_backend == "exact" or not self._validation["passed"]:
            return "exact"
        return "ivfpq"

    def _k(self, k):
        k = self.config.k_mem if k is None else k
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k must be a positive integer")
        return min(int(k), len(self.records))

    def exact_neighbors(self, key, k=None):
        query, k = _normalize(key), self._k(k)
        similarities = np.clip(self.keys @ query, -1.0, 1.0)
        ids = np.lexsort((np.arange(len(self.records)), -similarities))[:k]
        self._telemetry["exact_queries"] += 1
        return _readonly(ids), _readonly(similarities[ids])

    def index_neighbors(self, key, k=None):
        """Ungated ANN probe (also used by validation); never substitutes exact."""
        query, k = _normalize(key), self._k(k)
        ids, sims, stats = self.index.search(self.keys, query, k, self.config)
        self._telemetry["index_queries"] += 1
        self._telemetry["index_scanned_codes"] += stats["scanned_codes"]
        self._telemetry["index_shortlist_underfilled"] += int(stats["shortlist_size"] < min(self.config.shortlist, len(self.records)))
        self._telemetry["index_topk_underfilled"] += int(len(ids) < k)
        self._last_index_search = stats
        return ids, sims

    def _probabilities(self, fields, ranks=None):
        ranks = self._field_ranks if ranks is None else ranks
        normalized = []
        for values, rank in zip(fields, ranks):
            total = math.fsum(values.values())
            if not total > 0:
                raise ValueError("Cannot normalize an empty field distribution")
            probabilities = {v: float(p / total) for v, p in values.items()}
            normalized.append(dict(sorted(probabilities.items(), key=lambda item: (-item[1], rank[item[0]]))))
        return tuple(normalized)

    def _episode(self, ids, similarities):
        weights = np.exp(self.config.gamma * (similarities - np.max(similarities)))
        fields, first = ({}, {}, {}, {}), ({}, {}, {}, {})
        for row, weight in zip(ids, weights):
            for counts, ranks, value in zip(fields, first, _fields(self.records[int(row)])):
                counts[value] = counts.get(value, 0.0) + float(weight)
                ranks[value] = min(ranks.get(value, int(row)), int(row))
        return self._probabilities(fields, first)

    def joint_field_prediction(self, retrieval, word):
        """Return the weighted MAP (role, concept, boundary) for a selected word.

        Metadata comes only from retrieved episodic rows that contain this word,
        so independent marginal votes cannot synthesize an unseen field tuple.
        """
        similarities = np.asarray(retrieval.similarities, dtype=np.float64)
        indices = np.asarray(retrieval.indices, dtype=np.int64)
        if similarities.shape != indices.shape or not len(indices):
            raise ValueError("Joint prediction requires aligned nonempty episodic neighbors")
        weights = np.exp(self.config.gamma * (similarities - np.max(similarities)))
        masses, first, support = {}, {}, 0
        for row, weight in zip(indices, weights):
            record = self.records[int(row)]
            if record.token.text != word:
                continue
            fields = (record.role, record.concept, record.boundary)
            masses[fields] = masses.get(fields, 0.0) + float(weight)
            first[fields] = min(first.get(fields, int(row)), int(row))
            support += 1
        if not masses:
            return None
        total = math.fsum(masses.values())
        winner = min(masses, key=lambda fields: (-masses[fields], first[fields]))
        return {"fields": winner, "probability": float(masses[winner] / total),
                "support": support, "tuple_support": len(masses), "first_record": first[winner]}

    def node_probabilities(self, node):
        """All four node fields have Laplace mass on the full train vocabulary."""
        node = self.S.nodes[self._node_id(node)]
        alpha = self.config.laplace
        return tuple({value: (field.get(value, 0) + alpha) / (node.count + alpha * len(vocabulary))
                      for value in vocabulary}
                     for field, vocabulary in zip(node.field_counts, self.vocabulary))

    def _node_id(self, node):
        if isinstance(node, (bool, np.bool_)) or not isinstance(node, (int, np.integer)) or not 0 <= node < len(self.nodes):
            raise ValueError("previous_node must be a valid semantic node id or None")
        return int(node)

    def _nearest_node(self, query, ids=None):
        prototypes = self.S.prototypes
        if ids is not None:
            ids = np.asarray(ids, dtype=np.int64)
            prototypes = prototypes[ids]
        similarities = np.clip(prototypes @ query, -1.0, 1.0)
        if not similarities.size:
            raise IndexError("index 0 is out of bounds for axis 0 with size 0")
        # Ascending positions and first argmin preserve lexsort's stable ties.
        ties = np.flatnonzero(similarities == np.max(similarities))
        candidate_ids = ties if ids is None else ids[ties]
        winner = np.argmin(self.S.first_records[candidate_ids])
        return int(candidate_ids[winner]), float(similarities[ties[winner]])

    def retrieve(self, key, previous_node=None, use_semantic=None, force_exact=False):
        if type(force_exact) is not bool:
            raise ValueError("force_exact must be bool")
        query = _normalize(key)
        if previous_node is not None:
            previous_node = self._node_id(previous_node)
        if use_semantic is not None and not isinstance(use_semantic, (bool, np.bool_)):
            raise ValueError("use_semantic must be bool or None")
        enabled = self.config.semantic_enabled if use_semantic is None else bool(use_semantic)
        if self.effective_backend == "ivfpq" and not force_exact:
            ids, similarities = self.index_neighbors(query)
            if len(ids) < self._k(None):
                # Dev acceptance is not a guarantee that every future IVF probe
                # has K candidates. Do not silently drop votes on such a query.
                self._telemetry["inference_underfilled_exact_fallback"] += 1
                ids, similarities = self.exact_neighbors(query)
        else:
            ids, similarities = self.exact_neighbors(query)
        p_e = self._episode(ids, similarities)
        probabilities, p_s = p_e, None
        route, node, entropy, agreement = "global", None, None, None
        if enabled:
            node, _ = self._nearest_node(query)
            if previous_node is not None and self.graph[previous_node]:
                outgoing = self.graph[previous_node]
                total = sum(outgoing.values())
                edge_probabilities = {j: count / total for j, count in outgoing.items()}
                entropy = -math.fsum(p * math.log(p) for p in edge_probabilities.values())
                current, agreement = self._nearest_node(query, list(outgoing))
                fields = tuple(dict.fromkeys(vocabulary, 0.0) for vocabulary in self.vocabulary)
                for successor, weight in edge_probabilities.items():
                    for field, distribution in zip(fields, self.node_probabilities(successor)):
                        for value, probability in distribution.items():
                            field[value] += weight * probability
                p_s = self._probabilities(fields)
                if entropy < self.config.theta_h and agreement > self.config.theta_agree:
                    route, node = "pointer", current
                    mixture = tuple({value: (1 - self.config.lambda_r) * e.get(value, 0.0) +
                                     self.config.lambda_r * s.get(value, 0.0)
                                     for value in vocabulary}
                                    for e, s, vocabulary in zip(p_e, p_s, self.vocabulary))
                    probabilities = self._probabilities(mixture)
        self._telemetry["retrievals"] += 1
        self._telemetry["episode_steps"] += 1
        self._telemetry[f"{route}_steps"] += 1
        prediction = tuple(max(field, key=field.get) for field in probabilities)
        # These dictionaries are result-local; caller mutation cannot touch E/S.
        return Retrieval(ids, similarities, probabilities, prediction, dict(self.tokens),
                         route, node, entropy, agreement, p_e, p_s)

    def validate_index(self, validation_keys):
        """Measure recall@32, never training reconstruction accuracy.

        The caller must supply held-out dev data. Vectors alone cannot prove
        corpus provenance: we reject an all-train-direction replay, but retain
        shared causal START keys in a genuinely new-key validation set. Matching
        uses maximum coordinate error <=1e-12 after normalization. This avoids
        a false independent result from rescaling/rounding a training key.
        Rejected validation fails closed, including after an earlier pass.
        """
        def train_direction(query):
            for start in range(0, len(self.keys), self.config.index_chunk_size):
                block = self.keys[start:start + self.config.index_chunk_size]
                if np.any(np.max(np.abs(block - query), axis=1) <= 1e-12):
                    return True
            return False

        try:
            queries = _normalize(validation_keys, matrix=True)
            shared = sum(train_direction(query) for query in queries)
            if shared == len(queries):
                raise ValueError("Held-out validation requires independent keys, not an all-train-key replay")
        except (TypeError, ValueError, OverflowError) as error:
            self._validation = self._unvalidated()
            self._validation.update(status="rejected", reason=str(error))
            raise ValueError(str(error)) from error
        k, hits = min(32, len(self.records)), []
        for query in queries:
            exact, _ = self.exact_neighbors(query, k=32)
            approximate, _ = self.index_neighbors(query, k=32)
            hits.append(len(set(map(int, exact)) & set(map(int, approximate))))
        recall = sum(hits) / (len(queries) * k)
        passed = recall >= self.config.recall_min
        self._validation = {"status": "passed" if passed else "failed", "passed": passed,
                            "recall_at_32": recall, "threshold": float(self.config.recall_min),
                            "queries": len(queries), "neighbors": k, "hits": hits,
                            "independent_queries": len(queries) - shared, "shared_train_queries": shared,
                            "validation_sha256": hashlib.sha256(queries.tobytes()).hexdigest(),
                            "reason": None if passed else "recall_at_32_below_threshold"}
        return {**deepcopy(self._validation), "effective_backend": self.effective_backend}

    @property
    def report(self):
        n, dimension = self.keys.shape
        index = self.index
        populated = np.diff(index.list_offsets)
        fallback = ("explicit_exact_backend" if self.config.index_backend == "exact"
                    else self._validation["reason"])
        return {
            "records": n, "N_mem": n, "nodes": len(self.nodes),
            "requested_backend": self.config.index_backend, "effective_backend": self.effective_backend,
            "fallback_reason": fallback, "validation": deepcopy(self._validation),
            "index": {
                "implementation": "numpy_lloyd_residual_ivfpq", "built": True,
                "dimension": dimension, "nlist": len(index.coarse_centroids),
                "nprobe": self.config.nprobe, "effective_nprobe": min(self.config.nprobe, len(index.coarse_centroids)),
                "m": self.config.pq_m, "bits": self.config.pq_bits, "code_dtype": str(index.codes.dtype),
                "codewords_per_subquantizer": index.codebooks.shape[1],
                "used_codewords_per_subquantizer": [len(np.unique(index.codes[:, p])) for p in range(self.config.pq_m)],
                "populated_lists": int(np.count_nonzero(populated)), "list_sizes": populated.tolist(),
                "iterations": self.config.index_iterations, "assignment_chunk_size": self.config.index_chunk_size,
                "assignment_passes_per_codebook": self.config.index_iterations + 1,
                "empty_centroids": "retained, never dropped", "seed": self.config.seed,
                "shortlist": self.config.shortlist, "top_k": self.config.k_mem,
                "effective_top_k": min(self.config.k_mem, n), "rerank": "exact_cosine_then_earlier_record",
                "coarse_and_adc_metric": "squared_L2", "last_search": deepcopy(self._last_index_search),
                "underfilled_inference": "explicit exact fallback; validation scores the underfilled ANN result",
            },
            "semantic": {
                "enabled": self.config.semantic_enabled, "exact_groups": self._semantic_build["exact_groups"],
                "approximate_merges": len(self._semantic_build["merges"]),
                "merge_events": deepcopy(self._semantic_build["merges"]),
                "rare_nodes_retained": int(np.count_nonzero(self.S.counts < self.config.n_rare)),
                "n_rare": self.config.n_rare, "tau_merge": self.config.tau_merge, "tv_merge": self.config.tv_merge,
                "merge_fields": ["w", "r", "b"], "merge_tv": "full-train-vocabulary Laplace distributions",
                "consolidation": "document boundaries only; exact key-and-four-field bootstrap",
                "graph_edges": sum(len(edge) for edge in self.graph),
                "graph_transitions": sum(sum(edge.values()) for edge in self.graph),
                "laplace": self.config.laplace, "vocabulary_sizes": [len(v) for v in self.vocabulary],
                "prediction": "previous-node outgoing probabilities weight successor fields",
                "returned_node": "nearest current successor on pointer; nearest current global node otherwise",
                "theta_h": self.config.theta_h, "theta_agree": self.config.theta_agree, "lambda_r": self.config.lambda_r,
                "episode_every_step": True, "search_speedup_claimed": False,
            },
            "validation_policy": {"split": "caller-supplied held-out dev; provenance is not provable from vectors",
                                  "train_replay_max_coordinate_error": 1e-12,
                                  "train_replay_check_cost": "O(validation_queries*N*d), chunked",
                                  "shared_causal_keys": "included in measured recall"},
            "complexity": {
                "exact_query": "O(N*d + N log N), O(N) score/order workspace",
                "ivfpq_query": "O(nlist*d + nlist log nlist + nprobe*m*Ksub*dsub + C*m + C log C + L*d + L log L)",
                "ivfpq_symbols": "C=scanned codes<=N, L=min(C,shortlist), Ksub=min(256,N), dsub=d/m",
                "index_build": "O((iterations+1)*N*(nlist*d + m*Ksub*dsub)); distance workspace O(chunk*max(nlist,Ksub))",
                "semantic_build": "worst-case O(documents*S^2*(d+field_support)); no sublinear claim",
                "semantic_query": "global O(S*d + S log S); outgoing field mixture O(outdegree*sum(vocabulary_sizes))",
                "pointer": "E cost is always paid in addition to S cost",
            },
            "telemetry": dict(self._telemetry),
        }

    def _arrays(self):
        arrays = {"keys": self.keys, "semantic_prototypes": self.S.prototypes,
                  "semantic_counts": self.S.counts, "semantic_first_records": self.S.first_records,
                  "record_nodes": self.S.record_nodes}
        arrays.update({f"index_{name}": getattr(self.index, name) for name in IVFPQ.__dataclass_fields__})
        return arrays

    def _static_metadata(self):
        return {"schema": 1, "memory_config": {name: getattr(self.config, name) for name in _MEMORY_CONFIG},
                "records": [asdict(record) for record in self.records],
                "node_fields": [[[[value, count] for value, count in field.items()]
                                 for field in node.field_counts] for node in self.nodes],
                "graph": [[[target, count] for target, count in edge.items()] for edge in self.graph],
                "semantic_build": deepcopy(self._semantic_build)}

    def fingerprint(self):
        """Frozen-bank/index SHA-256; gate results and query telemetry excluded."""
        digest = hashlib.sha256(json.dumps(self._static_metadata(), sort_keys=True,
                                          separators=(",", ":"), allow_nan=False).encode("utf-8"))
        for name, array in sorted(self._arrays().items()):
            digest.update(json.dumps([name, array.dtype.str, list(array.shape)]).encode("ascii"))
            digest.update(array.tobytes(order="C"))
        return digest.hexdigest()

    def state_dict(self):
        metadata = self._static_metadata()
        metadata["validation"] = deepcopy(self._validation)
        metadata["fingerprint"] = self.fingerprint()
        return {"arrays": {name: _readonly(array) for name, array in self._arrays().items()},
                "metadata": metadata}

    @classmethod
    def from_state_dict(cls, payload, config):
        """Restore the saved graph, assignments and codebooks, WITHOUT refitting."""
        try:
            return cls._restore(payload, config)
        except (KeyError, TypeError, IndexError, OverflowError) as error:
            raise ValueError("Malformed memory checkpoint") from error

    @classmethod
    def _restore(cls, payload, config):
        metadata, arrays = deepcopy(payload["metadata"]), payload["arrays"]
        json.dumps(metadata, allow_nan=False)  # Metadata must survive the JSON-only checkpoint.
        if metadata["schema"] != 1 or metadata["memory_config"] != {name: getattr(config, name) for name in _MEMORY_CONFIG}:
            raise ValueError("Memory checkpoint schema/config mismatch")
        self = cls.__new__(cls)
        self._configure(config)
        records = []
        for row in metadata["records"]:
            row = dict(row)
            row["token"] = Token(**row["token"])
            records.append(Record(**row))
        self.records = _records(records)
        n, m = len(self.records), config.pq_m
        nlist = math.isqrt(n) + int(math.isqrt(n) ** 2 != n)
        nodes = len(metadata["node_fields"])
        if not nodes:
            raise ValueError("Memory checkpoint has no semantic nodes")

        def array(name, shape, dtype):
            value = np.asarray(arrays[name])
            if value.shape != shape or value.dtype != np.dtype(dtype) or not np.isfinite(value).all():
                raise ValueError(f"Invalid checkpoint array {name}")
            return _readonly(value)

        self.keys = array("keys", (n, 128), np.float64)
        prototypes = array("semantic_prototypes", (nodes, 128), np.float64)
        for name, value in (("keys", self.keys), ("prototypes", prototypes)):
            lengths = np.linalg.norm(value, axis=1)
            if not np.all((lengths == 0) | np.isclose(lengths, 1, rtol=0, atol=1e-12)):
                raise ValueError(f"Checkpoint {name} are not normalized")
        self.E = EpisodicBank(self.keys, self.records)
        self._lexicon()
        counts = array("semantic_counts", (nodes,), np.int64)
        first = array("semantic_first_records", (nodes,), np.int64)
        record_nodes = array("record_nodes", (n,), np.int64)
        if np.any(record_nodes < 0) or np.any(record_nodes >= nodes) or np.any(counts < 1):
            raise ValueError("Invalid semantic record assignments")
        if not np.array_equal(np.bincount(record_nodes, minlength=nodes), counts):
            raise ValueError("Semantic counts do not match train records")
        expected_first = np.full(nodes, n, dtype=np.int64)
        np.minimum.at(expected_first, record_nodes, np.arange(n))
        if not np.array_equal(first, expected_first) or np.any(np.diff(first) <= 0):
            raise ValueError("Semantic first-record order is invalid")
        semantic_nodes = []
        for node, fields in enumerate(metadata["node_fields"]):
            if len(fields) != 4:
                raise ValueError("Semantic nodes require all four fields")
            counters = []
            for f, pairs in enumerate(fields):
                counter = dict(pairs)
                if (len(counter) != len(pairs) or not set(counter) <= set(self.vocabulary[f])
                        or any(type(v) is not int or v < 1 for v in counter.values())
                        or sum(counter.values()) != int(counts[node])):
                    raise ValueError("Invalid semantic field counts")
                counters.append(MappingProxyType(counter))
            semantic_nodes.append(SemanticNode(prototypes[node], int(counts[node]), int(first[node]), tuple(counters)))
        edges = metadata["graph"]
        if len(edges) != nodes:
            raise ValueError("Invalid semantic graph size")
        for edge in edges:
            if (len(dict(edge)) != len(edge) or any(type(t) is not int or not 0 <= t < nodes
                                                  or type(c) is not int or c < 1 for t, c in edge)):
                raise ValueError("Invalid semantic graph edge")
        graph = tuple(MappingProxyType(dict(edge)) for edge in edges)
        if graph != _graph(self.records, record_nodes, nodes):
            raise ValueError("Semantic graph violates original train adjacency/document isolation")
        self.S = SemanticBank(prototypes, counts, first, record_nodes, tuple(semantic_nodes), graph)
        coarse = array("index_coarse_centroids", (nlist, 128), np.float64)
        assignments = array("index_assignments", (n,), np.int64)
        books = array("index_codebooks", (m, min(256, n), 128 // m), np.float64)
        codes = array("index_codes", (n, m), np.uint8)
        offsets = array("index_list_offsets", (nlist + 1,), np.int64)
        ids = array("index_list_ids", (n,), np.int64)
        if (np.any(assignments < 0) or np.any(assignments >= nlist) or np.any(codes >= min(256, n))
                or offsets[0] != 0 or offsets[-1] != n or np.any(np.diff(offsets) < 0)
                or not np.array_equal(np.sort(ids), np.arange(n))
                or not np.array_equal(ids, np.argsort(assignments, kind="stable"))
                or not np.array_equal(np.diff(offsets), np.bincount(assignments, minlength=nlist))):
            raise ValueError("Invalid IVFPQ codes or inverted lists")
        self.index = IVFPQ(coarse, assignments, books, codes, offsets, ids)
        self._semantic_build = metadata["semantic_build"]
        self._validation = metadata["validation"]
        self._check_saved_gate()
        self._telemetry, self._last_index_search = Counter(), None
        if self.fingerprint() != metadata["fingerprint"]:
            raise ValueError("Memory checkpoint fingerprint mismatch")
        return self

    def _check_saved_gate(self):
        gate = self._validation
        if (gate["status"] not in {"unvalidated", "rejected", "passed", "failed"}
                or type(gate["passed"]) is not bool
                or gate["threshold"] != self.config.recall_min
                or gate["neighbors"] != min(32, len(self.records))):
            raise ValueError("Invalid saved index validation gate")
        if gate["status"] in {"unvalidated", "rejected"}:
            if gate["passed"] or gate["queries"] != 0 or gate["hits"] or gate["recall_at_32"] is not None:
                raise ValueError("Unvalidated checkpoint cannot enable IVFPQ")
            return
        hits, queries, k = gate["hits"], gate["queries"], gate["neighbors"]
        if (type(queries) is not int or queries < 1 or len(hits) != queries
                or any(type(hit) is not int or not 0 <= hit <= k for hit in hits)
                or type(gate["independent_queries"]) is not int or gate["independent_queries"] < 1
                or type(gate["shared_train_queries"]) is not int or gate["shared_train_queries"] < 0
                or gate["independent_queries"] + gate["shared_train_queries"] != queries):
            raise ValueError("Invalid saved held-out recall measurements")
        recall = sum(hits) / (queries * k)
        passed = recall >= self.config.recall_min
        if (gate["recall_at_32"] != recall or gate["passed"] != passed
                or gate["status"] != ("passed" if passed else "failed")
                or gate["reason"] != (None if passed else "recall_at_32_below_threshold")):
            raise ValueError("Saved recall gate contradicts measured hits")
        digest = gate["validation_sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Missing held-out key checksum")

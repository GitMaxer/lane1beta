"""Immutable all-position memory and stable exponential retrieval votes."""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass

import numpy as np

from .state import EOS_TOKEN, HARD, NONE, State, Token


def stanza_tokens(document):
    result = []
    for sentence in document.sentences:
        words = sentence.words
        labels = {}

        def label(index, visited=frozenset()):
            if index in labels:
                return labels[index]
            if index in visited:
                raise ValueError("Cyclic Stanza dependency tree")
            word = words[index]
            relation = word.deprel.split(":")[0]
            if word.text in HARD:
                role = "BOUNDARY"
            elif word.lemma.lower() in {"not", "never", "no"}:
                role = "NEG"
            elif word.upos in {"VERB", "AUX"}:
                role = "PRED"
            elif relation in {"nsubj", "csubj"}:
                role = "SUBJ"
            elif relation == "obj":
                role = "OBJ"
            elif relation == "iobj":
                role = "IOBJ"
            elif word.upos in {"ADJ", "ADV", "NUM"} or relation in {"obl", "nmod"}:
                role = "MOD"
            elif word.head:
                role = label(word.head - 1, visited | {index})
            else:
                role = "PRED"
            labels[index] = role
            return role

        result.extend(Token(w.text, w.lemma, w.upos, w.deprel, w.head, label(i))
                      for i, w in enumerate(words))
    return result


def training_transitions(documents, vocabulary):
    transitions = []
    for document in documents:
        role = "START"
        for token in document:
            if role == "BOUNDARY" and token.upos != "PUNCT":
                role = "START"
            transitions.append((role, token, vocabulary.concept(token), token.role))
            role = "BOUNDARY" if token.text in HARD or role == "BOUNDARY" else token.role
        transitions.append((role, EOS_TOKEN, NONE, "EOS"))
    return transitions


def gold_fields(document, vocabulary):
    previous_boundary = False
    fields = []
    for token in document:
        fields.append((token.text, token.role, vocabulary.concept(token),
                       "BOUNDARY" if previous_boundary else "NONE"))
        previous_boundary = token.text in HARD
    fields.append(("EOS", "EOS", NONE, "EOS"))
    return fields


@dataclass(frozen=True)
class Record:
    token: Token
    role: str
    concept: int
    boundary: str


@dataclass(frozen=True)
class Retrieval:
    indices: np.ndarray
    similarities: np.ndarray
    scores: tuple
    prediction: tuple
    tokens: dict


class _SparseKeys:
    ndim = 2

    def __init__(self, data, indices, indptr, shape):
        self.data, self.indices, self.indptr = data, indices, indptr
        self.shape = shape

    def __matmul__(self, query):
        products = np.empty(self.data.size + 1, dtype=np.float64)
        products[:-1] = self.data * query[self.indices]
        products[-1] = 0
        result = np.add.reduceat(products, self.indptr[:-1])
        result[np.diff(self.indptr) == 0] = 0
        return result


class Memory:
    def __init__(self, keys, records):
        keys = (_SparseKeys(keys.data.copy(), keys.indices.copy(), keys.indptr.copy(), keys.shape)
                if isinstance(keys, _SparseKeys) else np.array(keys, dtype=np.float64, copy=True))
        self._initialize(keys, records)

    def _initialize(self, keys, records):
        self.keys = keys
        self.records = tuple(records)
        self.neighbor_cache = OrderedDict()
        self.neighbor_cache_hits = self.neighbor_cache_misses = 0
        self.neighbor_cache_capacity = 256
        if self.keys.ndim != 2 or self.keys.shape[0] != len(self.records) or not self.records:
            raise ValueError("Memory needs a nonempty key matrix and one record per row")
        arrays = self._key_arrays()
        if not np.isfinite(arrays[0]).all():
            raise ValueError("Non-finite memory key")
        for array in arrays:
            array.setflags(write=False)
        self._idf = self._compute_idf()

    def _compute_idf(self):
        # idf_x(a) = log(N_mem / (1 + freq_x(a))) is a per-candidate constant
        # derived only from the built train records; it never touches keys.
        total = len(self.records)
        counters = (Counter(record.token.text for record in self.records),
                    Counter(record.role for record in self.records),
                    Counter(record.concept for record in self.records),
                    Counter(record.boundary for record in self.records))
        return tuple({value: float(np.log(total / (1.0 + freq)))
                      for value, freq in counter.items()} for counter in counters)

    def idf_tables(self):
        return self._idf

    def _key_arrays(self):
        if isinstance(self.keys, np.ndarray):
            return (self.keys,)
        return (self.keys.data, self.keys.indices, self.keys.indptr)

    @classmethod
    def build(cls, documents, vectors, automaton, key_function):
        from itertools import chain

        from .state import LegacyPositionalKey

        documents = tuple(documents)
        count = sum(len(document) + 1 for document in documents)
        if not count:
            raise ValueError("Memory needs a nonempty key matrix and one record per row")
        legacy = isinstance(key_function, LegacyPositionalKey)
        records = [None] * count
        keys = None
        if legacy:
            # Legacy keys have at most 32 nonzeros despite their 8192 dimensions.
            capacity = count * 32
            index_dtype = np.int32 if capacity <= np.iinfo(np.int32).max else np.int64
            data = np.empty(capacity, dtype=np.float64)
            indices = np.empty(capacity, dtype=index_dtype)
            indptr = np.empty(count + 1, dtype=index_dtype)
            indptr[0] = 0
            used = 0
        row = 0
        for document in documents:
            state = State(vectors, automaton)
            for token, fields in zip(chain(document, (EOS_TOKEN,)), gold_fields(document, vectors.vocabulary)):
                key = np.asarray(key_function(state), dtype=np.float64)
                if key.ndim != 1 or not np.isfinite(key).all():
                    raise ValueError("Invalid memory key")
                if legacy:
                    if key.shape != (8192,):
                        raise ValueError("Legacy memory keys must have dimension 8192")
                    nonzero = np.flatnonzero(key)
                    if nonzero.size > 32:
                        raise ValueError("Legacy memory keys must have at most 32 nonzeros")
                    end = used + nonzero.size
                    indices[used:end] = nonzero
                    data[used:end] = key[nonzero]
                    used = end
                    indptr[row + 1] = used
                else:
                    if keys is None:
                        keys = np.empty((count, key.size), dtype=np.float64)
                    if key.shape != (keys.shape[1],):
                        raise ValueError("Inconsistent memory key dimension")
                    keys[row] = key
                records[row] = Record(token, fields[1], fields[2], fields[3])
                row += 1
                if token.text != "EOS":
                    state.advance(token, predicted_role=token.role, predicted_concept=fields[2])
        if row != count:
            raise AssertionError("Every train position and EOS must be stored, including duplicates")
        if legacy:
            data.resize(used, refcheck=False)
            indices.resize(used, refcheck=False)
            keys = _SparseKeys(data, indices, indptr, (count, 8192))
        memory = cls.__new__(cls)
        memory._initialize(keys, records)
        return memory

    def retrieve(self, key, gamma=10.0, use_idf=False):
        if gamma not in (10.0, 20.0):
            raise ValueError("The comparison permits only gamma=10 or gamma=20")
        key = np.asarray(key, dtype=np.float64)
        if key.shape != (self.keys.shape[1],) or not np.isfinite(key).all():
            raise ValueError("Invalid retrieval key")
        signature = key.tobytes()
        cached = self.neighbor_cache.get(signature)
        if cached is None:
            self.neighbor_cache_misses += 1
            similarities = self.keys @ key
            indices = np.lexsort((np.arange(len(self.records)), -similarities))[:32]
            similarities = similarities[indices]
            indices.setflags(write=False)
            similarities.setflags(write=False)
            self.neighbor_cache[signature] = (indices, similarities)
            if len(self.neighbor_cache) > self.neighbor_cache_capacity:
                self.neighbor_cache.popitem(last=False)
        else:
            self.neighbor_cache_hits += 1
            self.neighbor_cache.move_to_end(signature)
            indices, similarities = cached
        scores = ({}, {}, {}, {})
        first = ({}, {}, {}, {})
        tokens = {}
        for index, similarity in zip(indices, similarities):
            record = self.records[int(index)]
            weight = float(np.exp(gamma * similarity))
            values = (record.token.text, record.role, record.concept, record.boundary)
            tokens.setdefault(record.token.text, record.token)
            for field, value in enumerate(values):
                scores[field][value] = scores[field].get(value, 0.0) + weight
                first[field][value] = min(first[field].get(value, int(index)), int(index))
        if use_idf:
            # S_x(a) = idf_x(a) * sum_{i in TopK} exp(gamma*s_i) * 1[x_i == a].
            # Neighbors/similarities above are IDF-independent; only votes rescale.
            for field, score in enumerate(scores):
                weights = self._idf[field]
                for value in score:
                    score[value] *= weights[value]
        scores = tuple(dict(sorted(score.items(), key=lambda item: (-item[1], first[field][item[0]])))
                       for field, score in enumerate(scores))
        prediction = tuple(next(iter(score)) for score in scores)
        return Retrieval(indices, similarities, scores, prediction, tokens)

    def telemetry(self):
        from .state import OTHER
        concepts = Counter(record.concept for record in self.records)
        boundaries = Counter(record.boundary for record in self.records)
        total, eos = len(self.records), boundaries["EOS"]
        labels = {NONE: "NONE", OTHER: "OTHER"}
        for record in self.records:
            labels.setdefault(record.concept, (record.token.lemma, record.token.upos))
        arrays = self._key_arrays()
        content_idf = [weight for concept, weight in self._idf[2].items() if concept not in (NONE, OTHER)]
        idf = {"formula": "log(N_mem/(1+freq_x(a)))", "N_mem": total,
               "w": {"distinct": len(self._idf[0]), "EOS": self._idf[0].get("EOS"),
                     "min": min(self._idf[0].values()), "max": max(self._idf[0].values())},
               "r": dict(self._idf[1]),
               "c": {"NONE": self._idf[2].get(NONE), "OTHER": self._idf[2].get(OTHER),
                     "content_min": min(content_idf, default=None), "content_max": max(content_idf, default=None)},
               "b": {b: self._idf[3].get(b) for b in ("EOS", "BOUNDARY", "NONE")}}
        return {"N_mem": total, "clauses": eos, "tokens": total - eos,
                "EOS_share": eos / total, "K_mem": 32, "gamma": 10,
                "idf": idf,
                "concept_distribution": {
                    "denominator": total, "counts": {str(c): n for c, n in concepts.items()},
                    "OTHER_share": concepts[OTHER] / total, "NONE_share": concepts[NONE] / total,
                    "top10": [{"id": c, "concept": labels[c], "count": n, "share": n / total}
                              for c, n in sorted(concepts.items(), key=lambda row: (-row[1], row[0]))[:10]]},
                "boundary_distribution": {b: {"count": boundaries[b], "share": boundaries[b] / total}
                                          for b in ("EOS", "BOUNDARY", "NONE")},
                "neighbor_cache_capacity": self.neighbor_cache_capacity,
                "neighbor_cache_hits": self.neighbor_cache_hits, "neighbor_cache_misses": self.neighbor_cache_misses,
                "duplicates_removed": 0, "key_dimension": self.keys.shape[1],
                "immutable": all(not array.flags.writeable for array in arrays),
                "memory_key_bytes": sum(array.nbytes for array in arrays)}

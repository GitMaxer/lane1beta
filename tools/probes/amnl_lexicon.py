"""Experimental lossless lexical sidecar; no Flat runtime integration.

IDs are local to a lexicon snapshot. They are NOT GPT-2 or Lane1 token IDs.
The immutable byte expansion is the identity; learned segmentation is only a
proposal until evaluated on the native organism and against matched baselines.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math


@dataclass(frozen=True)
class Evidence:
    occurrences: int
    trace_stability: float
    prediction_gain: float


class Lexicon:
    """Append-only byte sequences, with a reversible earlier-token decomposition."""

    def __init__(self):
        self.units = [bytes([i]) for i in range(256)]
        self.parents = [() for _ in range(256)]
        self.index = {unit: i for i, unit in enumerate(self.units)}

    def add(self, parents):
        parents = tuple(parents)
        if len(parents) < 2 or any(type(i) is not int or i < 0 or i >= len(self.units) for i in parents):
            raise ValueError("a composite needs at least two existing IDs")
        raw = b"".join(self.units[i] for i in parents)
        if raw in self.index:
            return self.index[raw]
        i = len(self.units)
        self.units.append(raw)
        self.parents.append(parents)
        self.index[raw] = i
        return i

    def encode(self, raw, *, composites=True):
        if not isinstance(raw, bytes):
            raise TypeError("encode expects bytes")
        # A deliberately simple longest-match reference, not a speed claim.
        out, i = [], 0
        while i < len(raw):
            best = raw[i:i + 1]
            if composites:
                for candidate in self.units[256:]:
                    if len(candidate) > len(best) and raw.startswith(candidate, i):
                        best = candidate
            out.append(self.index[best])
            i += len(best)
        return out

    def decode(self, ids):
        result = []
        for i in ids:
            if type(i) is not int or i < 0 or i >= len(self.units):
                raise ValueError("unknown lexical ID")
            result.append(self.units[i])
        return b"".join(result)

    def byte_ids(self, ids):
        return list(self.decode(ids))

    def dumps(self):
        return json.dumps({"format": 1, "parents": self.parents[256:]}, separators=(",", ":"))

    @classmethod
    def loads(cls, text):
        data = json.loads(text)
        if not isinstance(data, dict) or set(data) != {"format", "parents"} or type(data["format"]) is not int or data["format"] != 1 or not isinstance(data["parents"], list):
            raise ValueError("invalid lexicon snapshot")
        lex = cls()
        for parents in data["parents"]:
            expected = len(lex.units)
            if not isinstance(parents, list) or lex.add(parents) != expected:
                raise ValueError("duplicate or invalid composite")
        return lex


def rank_candidates(documents, *, min_count=2, max_bytes=12, max_candidates=200):
    """Count in-document byte spans only; discovery never consumes evaluation data.

    These are subword candidates, not claimed linguistic morphemes. The bounded
    reference implementation is designed for small fixtures, not large corpora.
    """
    if type(min_count) is not int or min_count < 2 or type(max_bytes) is not int or max_bytes < 2 or type(max_candidates) is not int or max_candidates < 0:
        raise ValueError("invalid candidate limits")
    counts = Counter()
    for raw in documents:
        if not isinstance(raw, bytes):
            raise TypeError("documents must be bytes")
        for length in range(2, min(max_bytes, len(raw)) + 1):
            counts.update(raw[i:i + length] for i in range(len(raw) - length + 1))
    candidates = [(s, n) for s, n in counts.items() if n >= min_count]
    candidates.sort(key=lambda x: (-(len(x[0]) - 1) * x[1], x[0]))
    return candidates[:max_candidates]


def _finite_number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError):
        return False


def promote(lexicon, raw, evidence, *, min_occurrences=2, min_stability=0.8, min_gain=0.0):
    """Promote only measured evidence; never infer physical evidence from text.

    Caller must record measurement provenance and use train data only. This
    function cannot certify the causal validity of the supplied measurements.
    """
    if not isinstance(raw, bytes) or len(raw) < 2 or not isinstance(evidence, Evidence):
        raise ValueError("invalid candidate or evidence")
    if (type(min_occurrences) is not int or min_occurrences < 2
            or not _finite_number(min_stability) or not 0 <= min_stability <= 1
            or not _finite_number(min_gain) or min_gain < 0):
        raise ValueError("invalid promotion thresholds")
    if type(evidence.occurrences) is not int or evidence.occurrences < 0 or not _finite_number(evidence.trace_stability) or not 0 <= evidence.trace_stability <= 1 or not _finite_number(evidence.prediction_gain):
        raise ValueError("invalid evidence")
    if evidence.occurrences < min_occurrences or evidence.trace_stability < min_stability or evidence.prediction_gain < min_gain:
        return None
    if raw in lexicon.index:
        return lexicon.index[raw]
    return lexicon.add(lexicon.encode(raw))

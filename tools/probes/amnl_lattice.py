"""AMNL research codec. Exact byte identity, optional coarser routes, no response labels."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from types import MappingProxyType

from tools.probes.amnl_lexicon import Lexicon

# Boundary policy only. No polarities, roles or expected continuations go to the model.
NEG = frozenset(
    [
        "не",
        "ни",
        "нет",
        "без",
        "no",
        "not",
        "never",
        "neither",
        "nor",
        "don't",
        "doesn't",
        "won't",
        "can't",
    ]
)
SCAN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*|\s+|.", re.DOTALL)
LEVELS = ("byte", "fragment", "word", "phrase")


def spans(raw):
    """Keep offsets in source bytes, including malformed UTF-8 and combining marks."""
    if not isinstance(raw, bytes):
        raise TypeError("expected bytes")
    pos = 0
    for s in SCAN.findall(raw.decode("utf8", "surrogateescape")):
        end = pos + len(s.encode("utf8", "surrogateescape"))
        word = s[0].isalnum()
        protected = word and (
            any(c.isdigit() or c.isupper() for c in s)
            or s.casefold() in NEG
            or s.casefold().endswith(("n't", "n’t"))
        )
        yield pos, end, s, word, protected
        pos = end


def boundaries(raw):
    rows = list(spans(raw))
    for k, (i, end, word, alpha, protected) in enumerate(rows):
        if not alpha:
            continue
        yield i, end, "word"
        if protected:
            continue
        for stop in (k + 2, k + 4):
            if (
                stop >= len(rows)
                or rows[stop - 1][2] != " "
                or not rows[stop][3]
                or rows[stop][4]
            ):
                break
            yield i, rows[stop][1], "phrase"


@dataclass(frozen=True)
class Candidate:
    raw: bytes
    level: str
    count: int
    gain: float
    saving: int


def discover(docs):
    """Train-only continuation evidence. Predict a following byte from other documents.

    Compare leave-one-document-out context likelihood to a smoothed unigram.
    Affix proposals require distinct types on the opposite side of the cut.
    """
    hits = defaultdict(list)
    branches = defaultdict(set)
    base = Counter()
    bydoc = []
    for doc, raw in enumerate(docs):
        bydoc.append(Counter(raw))
        base.update(bydoc[-1])
        for i, j, level in boundaries(raw):
            u = raw[i:j]
            if 1 < len(u) <= 64:
                hits[level, u].append(
                    (
                        doc,
                        raw[j + 1 : j + 2]
                        if raw[j : j + 1] == b" "
                        else raw[j : j + 1],
                    )
                )
            if level != "word":
                continue
            word = u.decode()
            if word.isalpha() and word.islower() and len(word) <= 32:
                for cut in range(1, len(word)):
                    for side, s in (("left", word[:cut]), ("right", word[cut:])):
                        b = s.encode()
                        if 2 <= len(b) <= 16:
                            branches[side, b].add(u)
                            hits[side, b].append(
                                (
                                    doc,
                                    raw[i + len(b) : i + len(b) + 1]
                                    if side == "left"
                                    else raw[j : j + 1],
                                )
                            )
    total = base.total()
    lengths = [x.total() for x in bydoc]
    result = {}
    for (level, u), points in hits.items():
        if level in ("left", "right"):
            if len(branches[level, u]) < 2:
                continue
            level = "fragment"
        if len(points) < 2 or len({d for d, _ in points}) < 2:
            continue
        counts = Counter(b for _, b in points if b)
        own = Counter((d, b) for d, b in points if b)
        docsizes = Counter(d for d, b in points if b)
        gain = 0.0
        for (d, b), n in own.items():
            prior = (base[b[0]] - bydoc[d][b[0]] + 1) / (total - lengths[d] + 256)
            p = (counts[b] - n + 4 * prior) / (counts.total() - docsizes[d] + 4)
            gain += n * math.log2(p / prior)
        # Gross byte-token saving less one copy of the unit and a length byte.
        saving = len(points) * (len(u) - 1) - len(u) - 1
        candidate = Candidate(
            u, level, len(points), gain / max(1, counts.total()), saving
        )
        if u not in result or (level == "word" and result[u].level == "fragment"):
            result[u] = candidate
    return sorted(
        result.values(), key=lambda c: (-c.saving * (1 + 0.1 * max(0, c.gain)), c.raw)
    )


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class Stream:
    digest: str
    limit: int
    ids: tuple[int, ...]


def _freeze_trie(node):
    # The trie is derived from the exact serialized parent DAG. Prevent normal
    # Python mutation from changing encoding while its fingerprint stays fixed.
    return MappingProxyType({k: _freeze_trie(v) if isinstance(v, dict) else v for k, v in node.items()})


class Lattice:
    """Immutable revisions of the pilot's parent DAG. A read-only trie indexes paths.

    Use dumps/loads for snapshots and extend for a new immutable revision. This
    is API immutability, not protection against arbitrary Python introspection.
    """

    def __setattr__(self, name, value):
        if getattr(self, "_sealed", False):
            raise AttributeError("immutable lattice revision")
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        if getattr(self, "_sealed", False):
            raise AttributeError("immutable lattice revision")
        object.__delattr__(self, name)

    def __init__(self, parents=(), levels=()):
        if len(parents) != len(levels):
            raise ValueError("unpaired levels")
        lex = Lexicon()
        self.levels = ("byte",) * 256 + tuple(levels)
        self.trie = {}
        for k, row in enumerate(parents, 256):
            if (
                not 2 <= len(row) <= 64
                or any(type(t) != int or not 0 <= t < k for t in row)
                or sum(len(lex.units[t]) for t in row) > 64
                or lex.add(row) != k
            ):
                raise ValueError("invalid or duplicate unit")
            raw = lex.units[k]
            level = self.levels[k]
            if level == "fragment":
                if not (raw.decode().isalpha() and raw.decode().islower()):
                    raise ValueError("bad fragment")
            elif (0, len(raw), level) not in boundaries(raw):
                raise ValueError("illegal span")
            node = self.trie
            for b in raw:
                node = node.setdefault(b, {})
            node[None] = k
        self.units = tuple(lex.units)
        self.parents = tuple(lex.parents)
        self.trie = _freeze_trie(self.trie)
        self.fingerprint = digest(self.dumps().encode())
        self._sealed = True

    @classmethod
    def fit(cls, docs, size=384):
        if type(size) != int or size < 256:
            raise ValueError("size includes all bytes")
        pool = [c for c in discover(docs) if c.saving > 0]
        # Reserve capacity for productive fragments. Do not let phrases monopolize it.
        n = size - 256
        chosen = {}
        for level, quota in (
            ("fragment", n // 4),
            ("word", n // 2),
            ("phrase", n // 4),
            (None, n),
        ):
            for c in pool:
                if not quota or len(chosen) == n:
                    break
                if (level is None or level == c.level) and c.raw not in chosen:
                    chosen[c.raw] = c
                    quota -= 1
        current = cls()
        for level in LEVELS[1:]:
            current = current.extend([c for c in chosen.values() if c.level == level])
        return current

    def extend(self, candidates):
        seen = set(self.units)
        rows, levels = [], []
        for c in candidates:
            if c.raw not in seen:
                rows.append(self.encode(c.raw))
                levels.append(c.level)
                seen.add(c.raw)
        return Lattice(
            list(self.parents[256:]) + rows, list(self.levels[256:]) + levels
        )

    def qualify(self, c, within, against, *, min_similarity=0.8, margin=0.02):
        """Train-only physical evidence is required for online growth, fail closed."""
        values = (*within, *against)
        if (
            not 0 <= min_similarity <= 1
            or not 0 < margin <= 2
            or type(c.count) != int
            or not isinstance(c.raw, bytes)
            or type(c.saving) != int
            or len(within) < 2
            or len(against) < 2
            or not all(
                isinstance(v, (float, int))
                and not isinstance(v, bool)
                and math.isfinite(v)
                and -1 <= v <= 1
                for v in values
            )
            or not math.isfinite(c.gain)
            or c.gain <= 0
            or c.count < 3
            or c.saving <= 0
            or min(within) < min_similarity
            or min(within) - max(against) < margin
            or (len(self.encode(c.raw)) - 1) * c.count <= len(c.raw) + 1
        ):
            return self
        return self.extend([c])

    def dumps(self, limit=None):
        return json.dumps(
            [1, self.parents[256:limit], self.levels[256:limit]], separators=(",", ":")
        )

    @classmethod
    def loads(cls, s):
        version, parents, levels = json.loads(s)
        if (
            type(version) != int
            or version != 1
            or not isinstance(parents, list)
            or not isinstance(levels, list)
        ):
            raise ValueError("snapshot format")
        return cls(parents, levels)

    def freeze(self, raw, **options):
        return Stream(
            self.fingerprint, len(self.units), tuple(self.encode(raw, **options))
        )

    def replay(self, stream):
        if (
            type(stream.limit) != int
            or not 256 <= stream.limit <= len(self.units)
            or digest(self.dumps(stream.limit).encode()) != stream.digest
            or any(type(i) != int or not 0 <= i < stream.limit for i in stream.ids)
        ):
            raise ValueError("foreign or out-of-epoch stream")
        return self.decode(stream.ids)

    def decode(self, ids):
        parts = []
        for t in ids:
            if type(t) != int or not 0 <= t < len(self.units):
                raise ValueError("invalid unit")
            parts.append(self.units[t])
        return b"".join(parts)

    def route(self, raw, *, last_windows, remaining_ticks, ticks_per_unit):
        """Use only the *previous* observation. Never read a target or current rollout.

        No Mesh contact favours constituent detail. When even a word-level pass
        would exceed a caller's transport budget, prefer shorter admissible paths.
        Cost is a scheduling estimate, not the Flat clock or a hard budget.
        """
        if (
            type(remaining_ticks) is not int
            or remaining_ticks < 0
            or type(ticks_per_unit) is not int
            or ticks_per_unit < 1
        ):
            raise ValueError("invalid transport budget")
        wins = []
        for ticks, winners, spikes in last_windows:
            if (
                any(type(x) is not int or x < 0 for x in (ticks, winners, spikes))
                or not ticks
            ):
                raise ValueError("invalid observation")
            wins.append(winners > 0)
        uncertainty = 1 - sum(wins) / len(wins) if wins else 1.0
        detail = self.encode(raw, max_level="word")
        if not detail:
            return []
        pressure = max(0.0, 1 - remaining_ticks / (len(detail) * ticks_per_unit))
        return self.encode(raw, pressure=pressure, uncertainty=uncertainty)

    def encode(self, raw, *, max_level="phrase", uncertainty=0.0, pressure=0.0):
        """DP over observed spans. Uncertainty opens phrases, pressure favors shorter routes."""
        if not isinstance(raw, bytes):
            raise TypeError("expected bytes")
        if not (0 <= uncertainty <= 1 and 0 <= pressure <= 1):
            raise ValueError("controls must lie in [0,1]")
        ceiling = LEVELS.index(max_level)
        if ceiling == 0 or len(self.units) == 256:
            return list(raw)
        allowed = set(boundaries(raw))
        n = len(raw)
        costs = [0.0] * (n + 1)
        next_id = [0] * n
        for i in range(n - 1, -1, -1):
            best = (1 + costs[i + 1], raw[i])
            node = self.trie
            for j in range(i, min(i + 64, n)):
                node = node.get(raw[j])
                if node is None:
                    break
                t = node.get(None)
                if t is None:
                    continue
                level = self.levels[t]
                if LEVELS.index(level) > ceiling or (
                    level != "fragment" and (i, j + 1, level) not in allowed
                ):
                    continue
                penalty = (
                    (j - i) * uncertainty * (1 - pressure) if level == "phrase" else 0
                )
                best = min(best, (1 + penalty + costs[j + 1], t))
            costs[i], next_id[i] = best
        out = []
        i = 0
        while i < n:
            out.append(next_id[i])
            i += len(self.units[next_id[i]])
        return out

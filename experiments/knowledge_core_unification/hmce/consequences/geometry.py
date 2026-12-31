"""Learn a 64D effect from language, then compare it to named demonstrations.

Only the reference transitions carry category names. Inference has no access to
the world or the text of the lessons. All scores are provisional.
"""

from dataclasses import dataclass

import numpy as np

from ..input_geometry.geometry import D, Geometry, rank, unit
from ..input_geometry.sensory import Stimulus, freeze


def _keys(cues):
    if not len(cues) or not all(isinstance(c, Stimulus) for c in cues):
        raise ValueError("expected a batch of observed cues")
    return [frozenset(v.tobytes() for v in c.tokens if v.any()) for c in cues]


def _design(rows, vocabulary):
    index = {x: i for i, x in enumerate(vocabulary)}
    x = np.zeros((len(rows), len(vocabulary)))
    for i, row in enumerate(rows):
        for v in row:
            if v in index:
                x[i, index[v]] = 1
    return x


def _vectors(x, n):
    x = np.asarray(x)
    if (
        x.shape != (n, D)
        or x.dtype.kind != "f"
        or not np.isfinite(x).all()
        or np.max(np.abs(x), initial=0) > 1e8
    ):
        raise ValueError("expected finite rows of 64 real coordinates")
    return x.astype(float)


@dataclass(frozen=True, eq=False)
class CueMap:
    """Dual ridge fit over distinct cortical events. No identity channel for the row."""

    keys: tuple[bytes, ...]
    gain: np.ndarray
    weights: np.ndarray

    @classmethod
    def fit(cls, cues, outcomes):
        rows = _keys(cues)
        if not 2 <= len(rows) <= 512:
            raise ValueError("need 2 to 512 independent lessons")
        y = unit(_vectors(outcomes, len(rows)))
        vocab = sorted(set.union(set(), *rows))
        x = _design(rows, vocab)
        count = x.sum(axis=0)
        # Shared frame events do not identify a particular transformation.
        keep = count < len(rows)
        gain = np.log(len(rows) / count[keep])
        x = unit(x[:, keep] * gain)
        beta = x.T @ np.linalg.solve(x @ x.T + 0.1 * np.eye(len(rows)), y)
        return cls(
            tuple(vocab[i] for i in np.flatnonzero(keep)), freeze(gain), freeze(beta)
        )

    def predict(self, cues):
        x = unit(_design(_keys(cues), self.keys) * self.gain)
        return unit(x @ self.weights)


def scene(cues):
    """The same representation on both sides lets unchanged content cancel."""
    _keys(cues)
    return np.stack([unit(c.tokens.astype(float)).sum(0) for c in cues])


def expand(cues):
    return [
        Stimulus(c.pooled, np.vstack((c.tokens, c.parts)), np.empty((0, D)))
        for c in cues
    ]


def changes(before, after):
    return _vectors(after, len(before)) - _vectors(before, len(before))


@dataclass(frozen=True, eq=False)
class EffectMap:
    reference: np.ndarray
    language: CueMap

    @classmethod
    def fit(cls, reference, labels, cues, effects):
        """Use an independently ordered reference bank. No lesson labels."""
        ids = np.asarray(labels)
        if ids.shape != (D,) or ids.dtype.kind not in "iu" or set(ids) != set(range(D)):
            raise ValueError("one reference per named category")
        bank = unit(_vectors(reference, D)[np.argsort(ids)])
        if np.any(np.linalg.norm(bank, axis=1) < 0.99):
            raise ValueError("unobserved reference effect")
        return cls(freeze(bank), CueMap.fit(cues, effects))

    def scores(self, cues):
        return self.language.predict(cues) @ self.reference.T

    @property
    def parameter_bytes(self):
        return (
            sum(map(len, self.language.keys))
            + self.language.gain.nbytes
            + self.language.weights.nbytes
            + self.reference.nbytes
        )


def eligible(scores):
    """A provisional route only. Keep weak, conflicting, or absent support out."""
    _, peak, gap = rank(scores)
    return (peak >= 0.35) & (gap >= 0.08)


def combine(base, evidence):
    """Return a new 64D ranking and decision mask. Never mutate the teacher."""
    base = _vectors(base, len(base))
    evidence = _vectors(evidence, len(base))
    _, _, gap = rank(unit(base))
    use = eligible(evidence) & (gap < 0.30)
    return np.where(use[:, None], evidence, base), use


@dataclass(frozen=True, eq=False)
class Route:
    scores: np.ndarray
    via_effect: bool
    supported: bool

    def __post_init__(self):
        if (
            type(self.via_effect) is not bool
            or type(self.supported) is not bool
            or (self.supported and not self.via_effect)
        ):
            raise ValueError("a route needs a boolean decision")
        object.__setattr__(self, "scores", freeze(_vectors([self.scores], 1)[0]))

    @property
    def supported_candidates(self):
        return self.ranking[:1] if self.supported else ()

    @property
    def ranking(self):
        from ..schema import LABELS

        ordered, _, gap = rank(self.scores[None])
        if gap[0] <= 1e-7:
            return ()
        return tuple(LABELS[i] for i in ordered[0, :2] if self.scores[i] > 0)

    @property
    def execution_permitted(self):
        return False


@dataclass(frozen=True, eq=False)
class Evidence:
    """Independent lexical support for the incumbent and for each lesson."""

    lesson: frozenset
    anchors: tuple[frozenset, ...]
    families: tuple[frozenset, ...]
    roots: tuple[frozenset, ...]

    @classmethod
    def fit(cls, train, axis, lessons):
        from collections import Counter, defaultdict

        seen = defaultdict(set)
        for keys, y in zip(_keys(train), axis, strict=True):
            if y not in range(D):
                raise ValueError("invalid training category")
            for key in keys:
                seen[key].add(int(y))
        counts = Counter(key for row in _keys(lessons) for key in row)
        rare = {key: ids for key, ids in seen.items() if len(ids) <= 8}
        candidates = frozenset(
            k for k, n in counts.items() if n == 1 and len(seen.get(k, ())) <= 8
        )
        return cls(
            candidates,
            tuple(
                frozenset(k for k, ids in rare.items() if i in ids) for i in range(D)
            ),
            tuple(_keys(expand(lessons))),
            tuple(_keys(lessons)),
        )

    def support(self, cues, used, *, single=False):
        """Raw ranks can survive weak fragments. Candidate emission requires support."""

        def covered(whole, events):
            if whole & self.lesson and (
                single
                or any(
                    2 * len(whole & group & self.lesson) >= len(whole)
                    for group in self.roots
                )
            ):
                return True
            return any(
                len(events & family) >= max(2, (len(events) + 1) // 2)
                for family in self.families
            )

        return np.array(
            [
                use and covered(whole, events)
                for use, whole, events in zip(
                    used, _keys(cues), _keys(expand(cues)), strict=True
                )
            ],
            dtype=bool,
        )

    def read(self, cues, base, effects, *, protection="anchor", fallback=None):
        rows = _keys(cues)
        base = _vectors(base, len(rows))
        incumbent, _, gap = rank(unit(base))
        anchored = np.array(
            [
                bool(keys & self.anchors[i])
                for keys, i in zip(rows, incumbent[:, 0], strict=True)
            ]
        )
        filtered = []
        for c in cues:
            tokens = [v for v in c.tokens if v.tobytes() in self.lesson]
            filtered.append(
                Stimulus(
                    c.pooled, np.stack(tokens) if tokens else np.zeros((1, D)), c.parts
                )
            )
        x = effects.scores(filtered)
        if protection == "anchor":
            hold = anchored
        elif protection == "margin":
            hold = gap >= 0.30
        elif protection == "both":
            hold = anchored & (gap >= 0.30)
        else:
            raise ValueError("unknown protection")
        if fallback is not None:
            missing = np.flatnonzero(~hold & ~eligible(x))
            if len(missing):
                x[missing] = fallback.scores(expand([cues[i] for i in missing]))
        use = eligible(x) & ~hold
        # Lexicographic merge. Expose a rank, never a posterior probability.
        # Add one above the maximum only to the new winner. Preserve all runners.
        output = base.copy()
        idx = np.flatnonzero(use)
        win = x[idx].argmax(1)
        output[idx, win] = np.maximum(0.0, output[idx].max(1)) + 1.0
        return output, use


@dataclass(frozen=True, eq=False)
class GroundedRouter:
    base: Geometry
    effects: EffectMap
    evidence: Evidence
    fallback: EffectMap | None = None

    @classmethod
    def fit(cls, train, axis, state, groups, reference, labels, lessons, effects):
        """Learn two independent vocabularies. Labels describe only the reference."""
        geometry = Geometry.fit(train, axis, state, groups, retain_length=True)
        return cls(
            geometry,
            EffectMap.fit(reference, labels, lessons, effects),
            Evidence.fit(train, axis, lessons),
            EffectMap.fit(reference, labels, expand(lessons), effects),
        )

    def route(self, cue):
        scores, _ = self.base.scores([cue])
        merged, used = self.evidence.read(
            [cue], scores, self.effects, fallback=self.fallback
        )
        return Route(
            merged[0], bool(used[0]), bool(self.evidence.support([cue], used)[0])
        )

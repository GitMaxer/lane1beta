"""03.3.5. Input-only lexical separation and query maps with omitted anchors.

The readout has no access to the expected word, speaker decisions, labels,
scores or the position of a case in an evaluation panel.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from tools.probes.frontier_initiation import Plan
from tools.probes.frontier_role_space import DIM, Calibration, frozen, plan as role_plan, rows

ARMS = ("stock", "direct", "full", "shuffle", "omit", "transport", "bank")
COHORTS = ("native", "contrast")
SEEDS = (1903, 1904, 1905, 1906)
CONTROL = ("stock", "transport", "bank")
FLOOR = .85


def distinctive(documents):
    """Document frequency over distinct input sentences only."""
    docs = set(tuple(p) for p in documents)
    counts = Counter(i for doc in docs for i in set(doc))
    return frozenset(i for i, n in counts.items() if 2 <= n <= len(docs)/4)


def cue_in(tokens, eligible):
    candidates = eligible.intersection(tokens)
    return next(iter(candidates)) if len(candidates) == 1 else None


def separate(raw, cue, floor=FLOOR):
    """Shortest rotation imposing a minimum cosine while keeping query energy."""
    v, x = rows([raw, cue])
    if not 0 < floor < 1:
        raise ValueError("invalid floor")
    similarity = float(v @ x)
    if similarity >= floor:
        return None
    other = v-similarity*x
    if np.linalg.norm(other) < 1e-10:
        return None
    return math.hypot(*raw)*(floor*x+math.sqrt(1-floor*floor)*rows(other))


@dataclass(frozen=True, eq=False)
class Transfer:
    """Ridge correction to a shared scalar transport in all 64 dimensions."""
    origin: np.ndarray
    inputs: np.ndarray
    weights: np.ndarray
    gain: float

    @classmethod
    def fit(cls, source, prepared, ridge=.05):
        a, b = rows(source), rows(prepared)
        if a.ndim != 2 or b.shape != a.shape or len(a) < 2 or not (math.isfinite(ridge) and ridge > 0):
            raise ValueError("bad anchors")
        u, v = a.mean(0), b.mean(0)
        x, y = a-u, b-v
        energy = float(np.sum(x*x))
        if energy <= 1e-10:
            raise ValueError("collapsed source span")
        gain = float(np.clip(np.sum(x*y)/energy, 0., 1.))
        weights = np.linalg.solve(x@x.T+ridge*np.eye(len(a)), y-gain*x)
        return cls(frozen([u, v]), frozen(x), frozen(weights), gain)

    def project(self, direction):
        delta = rows(direction)-self.origin[0]
        return rows(self.origin[1]+self.gain*delta+(delta @ self.inputs.T) @ self.weights)


@dataclass(frozen=True, eq=False)
class Maps:
    codes: np.ndarray
    full: Calibration
    shuffle: Calibration
    omit: tuple
    transport: tuple

    @classmethod
    def fit(cls, source, prepared):
        x, y = rows(source), rows(prepared)
        if x.ndim != 2 or x.shape != y.shape or len(x) < 3 or len(x) > DIM:
            raise ValueError("invalid alignment panel")
        folds = [(np.delete(x, i, 0), np.delete(y, i, 0)) for i in range(len(x))]
        return cls(frozen(x), Calibration.fit(x, y), Calibration.fit(x, np.roll(y, 1, axis=0)),
                   tuple(Calibration.fit(a, b) for a, b in folds),
                   tuple(Transfer.fit(a, b) for a, b in folds))

    def apply(self, arm, direct):
        if arm in ("full", "shuffle"):
            return getattr(self, arm).project(direct), {"anchors": len(self.codes)}
        if arm not in ("omit", "transport"):
            raise ValueError("unknown calibration")
        # A match only excludes an input and its corresponding activation.
        # Neither the winning index nor a vocabulary ID specifies the output.
        scores = self.codes @ direct
        i = int(np.argmax(scores))
        if scores[i] < .8 or scores[i]-np.delete(scores, i).max() <= .05:
            return direct, {"anchors": 0, "fold": None}
        fit = getattr(self, arm)[i]
        return fit.project(direct), dict(anchors=len(self.codes)-1, fold=i,
                                         gain=getattr(fit, "gain", 0.))


def attract(direct, bank):
    """Optional unlabeled read from frozen native CA3, independent of calibration."""
    if len(bank) == 0:
        return direct, {"pole": None}
    poles = rows(bank)
    if poles.ndim != 2:
        raise ValueError("bad pole bank")
    scores = poles @ direct
    i = int(np.argmax(scores))
    gap = float(scores[i]-np.delete(scores, i).max()) if len(scores) > 1 else 2.
    accepted = bool(scores[i] >= .45 and gap > .08)
    return (poles[i] if accepted else direct), dict(
        pole=i if accepted else None, pole_gap=gap, pole_score=float(scores[i]))


def plan(base, prompt, arm, encode, maps, bank):
    if arm not in ARMS:
        raise ValueError("unknown condition")
    ref = role_plan(base, prompt, "stock" if arm == "stock" else "direct", encode, None)
    if ref.route["status"] != "addressed" or arm == "direct":
        return ref
    direction = rows(ref.first)
    try:
        v, meta = attract(direction, bank) if arm == "bank" else maps.apply(arm, direction)
    except (ValueError, np.linalg.LinAlgError):
        return Plan(base, base, dict(status="degenerate"))
    return Plan(tuple((math.hypot(*base)*v).tolist()), ref.later,
                dict(ref.route, **meta, shift=float(direction @ v)))

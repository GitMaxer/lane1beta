"""Virtual typed fibres, a 64-wide projection, and a masked local readout."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from types import MappingProxyType

import numpy as np

from .schema import AXES, INDEX, LABELS, REVIEW, Profile, agreement


def unit(x):
    a = np.asarray(x)
    if a.shape != (64,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("one finite real 64D signal required")
    a = a.astype(np.float64)
    scale = np.abs(a).max()
    if not 0 < scale < np.inf:
        raise ValueError("undefined orientation")
    if 0.1 <= scale <= 1.0 and abs(np.linalg.norm(a) - 1) <= 1e-15:
        return np.frombuffer(a.tobytes(), dtype=np.float64)
    a /= scale
    return np.frombuffer((a / np.linalg.norm(a)).tobytes(), dtype=np.float64)


@lru_cache(maxsize=64)
def _binding(index):
    rng = np.random.default_rng(86401 + index)
    return rng.permutation(64), rng.choice([-1, 1], 64)


@dataclass(frozen=True)
class Match:
    angle: float
    typed: float | None
    state: float | None

    @property
    def score(self):
        parts = [v for v in (self.angle, self.typed, self.state) if v is not None]
        return sum(parts) / len(parts)


@dataclass(frozen=True, eq=False)
class Code:
    """One full orientation per active category, stored in factorized form."""

    x: np.ndarray
    profile: Profile
    directions: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        if type(self.profile) is not Profile:
            raise TypeError("Profile required")
        object.__setattr__(self, "x", unit(self.x))
        tags = dict(self.profile.categories)
        if not self.directions.keys() <= tags.keys():
            raise ValueError("orientation without a category")
        fixed = {k: unit(v) for k, v in self.directions.items()}
        object.__setattr__(self, "directions", MappingProxyType(fixed))

    def fiber(self, name):
        if name not in INDEX:
            raise KeyError(name)
        strength = dict(self.profile.categories).get(name)
        if strength is None:
            return None
        # The constant coordinate preserves type even for orthogonal orientations.
        return (
            (2 * strength - 1)
            * np.r_[1.0, self.directions.get(name, self.x)]
            / np.sqrt(2)
        )

    def match(self, row: Code):
        """Query-directed inner products. Each requested axis has one vote."""
        angle = float(np.clip(self.x @ row.x, -1, 1))
        requested = dict(self.profile.categories)
        stored = dict(row.profile.categories)
        votes = []
        for axis in AXES.values():
            # Missing/uncertain contributes zero. Negative evidence has its own sign.
            total = weight = 0.0
            for k in axis:
                q = 2 * requested.get(k, 0.5) - 1
                if not q:
                    continue
                r = 2 * stored.get(k, 0.5) - 1
                local = angle
                if k in self.directions or k in row.directions:
                    local = float(
                        np.clip(
                            self.directions.get(k, self.x)
                            @ row.directions.get(k, row.x),
                            -1,
                            1,
                        )
                    )
                total += q * r * (1 + local) * 0.5
                weight += abs(q)
            if weight:
                votes.append(total / max(1.0, weight))
        typed = sum(votes) / len(votes) if votes else None
        fields = dict(row.profile.fields)
        state = [
            2 * agreement(k, v, fields[k]) - 1 if k in fields else 0.0
            for k, v in self.profile.fields
        ]
        return Match(angle, typed, sum(state) / len(state) if state else None)

    def compact(self):
        """Lossy fixed-width input to the EC component, never an identity."""
        signals = [(k, 2 * v - 1) for k, v in self.profile.categories if v != 0.5]
        if not signals:
            return self.x
        delta = np.zeros(64)
        for k, weight in signals:
            p, s = _binding(INDEX[k])
            delta += weight * self.directions.get(k, self.x)[p] * s
        return unit(self.x + delta / max(1.0, sum(w * w for _, w in signals) ** 0.5))


class Classifier:
    """One weighted ridge head per category. Unlabelled coordinates never vote."""

    def __init__(self, examples):
        # Only input orientations enter X, never targets, IDs, or state metadata.
        rows = [r for r in examples if r.profile.support > 0 and r.profile.categories]
        self.heads = {}
        if not rows:
            return
        x = np.stack([r.x for r in rows])
        gains = np.array([r.profile.gain for r in rows])
        support = np.array([r.profile.support for r in rows])
        labels = [dict(r.profile.categories) for r in rows]
        for name in LABELS:
            # Learning to detect a gap does not license learning its contents.
            weights = support if name in REVIEW else gains
            mask = [i for i, t in enumerate(labels) if name in t and weights[i] > 0]
            y = np.array([labels[i][name] for i in mask])
            if (y > 0.5).sum() < 2 or (y < 0.5).sum() < 2:
                continue
            w = weights[mask]
            a = x[mask]
            center = np.average(a, axis=0, weights=w)
            base = np.average(y, weights=w)
            z = a - center
            zw = z.T * w
            slope = np.linalg.solve(zw @ z + 0.25 * np.eye(64), zw @ (y - base))
            if np.linalg.norm(slope) > 1e-10:
                self.heads[name] = (slope, base - center @ slope)

    def predict(self, signal):
        x = unit(signal)
        return Profile(
            {
                k: float(np.clip(x @ slope + bias, 0, 1))
                for k, (slope, bias) in self.heads.items()
            }
        )

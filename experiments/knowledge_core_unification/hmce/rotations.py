"""Orthogonal law families under a common change of frame on both ends of a link."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .concepts import _complete, _gain, _moments, _ratio
from .discovery import frozen
from .geometry import unit
from .operators import Key


@dataclass(frozen=True, eq=False)
class RotationClass:
    """An empirical class of isometries. Reflections are included."""

    members: tuple[Key, ...]
    cosines: np.ndarray
    spread: float


@dataclass(frozen=True, eq=False)
class AlignedTransfer:
    target: Key
    rotation_class: RotationClass | None
    matrix: np.ndarray
    offset: np.ndarray
    support: int

    def apply(self, x):
        v = unit(x)
        y = self.offset + v @ self.matrix
        return unit(y) if np.linalg.norm(y) > 1e-12 else v


def _distance(a, b):
    if len(a) != len(b):
        return np.inf
    return float(np.max(np.abs(a - b)))


def _align(rows, dst, *, complete):
    """Joint PCA and weighted orthogonal Procrustes, row-vector convention."""
    x, y, w, mx, my = _moments(rows)
    root = np.sqrt(w[:, None])
    x = (x - mx) * root
    y = (y - my) * root
    _, s, vt = np.linalg.svd(np.vstack([x, y]), full_matrices=False)
    energy = np.cumsum(s * s)
    if energy[-1] < 1e-10:
        return ()
    rank = int(np.searchsorted(energy, 0.995 * energy[-1])) + 1
    if not 2 <= rank <= 12:
        return ()
    basis = vt[:rank].T
    u, s, vt = np.linalg.svd((x @ basis).T @ (y @ basis))
    # Do not hallucinate a whole frame from multiple unconstrained axes.
    if s[0] < 1e-10 or sum(s > 0.001 * s[0]) != rank - int(complete):
        return ()
    if complete and len(rows) != rank:
        return ()
    candidates = []
    for sign in (1.0, -1.0, 0.0) if complete else (1.0,):
        scaled = u.copy()
        scaled[:, -1] *= sign
        rot = scaled @ vt
        spectrum = frozen(np.linalg.eigvalsh((rot + rot.T) * 0.5))
        matrix = frozen(basis @ rot @ basis.T)
        op = AlignedTransfer(dst, None, matrix, frozen(my - mx @ matrix), len(rows))
        candidates.append((spectrum, op))
    return candidates


def _drift(reference, dst, *samples):
    """Replicate the spectrum, never using the resulting matrices as predictors."""
    spread = 0.0
    for rows in samples:
        check = _align(rows, dst, complete=False)
        if not check:
            return np.inf
        spread = max(spread, _distance(reference, check[0][0]))
    return spread


def rotations_for(graph, donors, train, cal, review, transfers, rejected, stable):
    """Identify frame-independent classes, then test unique completions in rare links."""
    spectra, radii = {}, {}
    for src, dst in donors.items():
        candidates = _align(train[src], dst, complete=False)
        if not candidates:
            continue
        signature, op = candidates[0]
        if all(np.isfinite(_ratio(graph, op, v.get(src, ()))) for v in (cal, review)):
            radius = _drift(signature, dst, cal[src], review[src]) if stable else 0.035
            if radius <= 0.035:
                spectra[src] = signature
                radii[src] = radius
    distances = {}
    for a, b in combinations(spectra, 2):
        d = _distance(spectra[a], spectra[b])
        tolerance = min(0.035, max(0.003, 1.5 * (radii[a] + radii[b])))
        if d <= tolerance:
            distances[a, b] = distances[b, a] = d
    classes = tuple(
        RotationClass(
            keys,
            frozen(np.mean([spectra[s] for s in keys], axis=0)),
            max(distances[a, b] for a, b in combinations(keys, 2)),
        )
        for keys in _complete(spectra, distances)
    )
    for src, reason in list(rejected.items()):
        if reason != "no_law" or not classes:
            continue
        rows = train[src]
        dst = rows[0].target
        candidates = _align(rows, dst, complete=True)
        if not candidates:
            rejected[src] = "underdetermined_frame"
            continue
        # The zero completion provides a baseline without an inferred sign.
        options = [
            (family, op)
            for signature, op in candidates[:2]
            for family in classes
            if _distance(family.cosines, signature) <= 0.08
        ]
        if len(options) != 1:
            rejected[src] = "ambiguous_frame" if options else "no_matching_frame"
            continue
        family, op = options[0]
        if not all(
            np.isfinite(_ratio(graph, op, v.get(src, ()))) for v in (cal, review)
        ):
            rejected[src] = "unconfirmed_frame"
            continue
        if stable and _drift(family.cosines, dst, cal[src], review[src]) > 0.035:
            rejected[src] = "unstable_frame"
            continue
        if not _gain(graph, op, rows, cal[src], review[src], (candidates[2][1].apply,)):
            rejected[src] = "no_alignment_gain"
            continue
        transfers[src] = AlignedTransfer(dst, family, op.matrix, op.offset, len(rows))
        del rejected[src]
    return classes

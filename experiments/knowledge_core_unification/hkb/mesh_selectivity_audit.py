"""HKB-11 diagnostic only: is there useful ordering before abstention?

Use privileged form membership to spend exactly the same four half-steps.
Never import this module from the reader or use its ranks to grant a read.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np

from .contract import require
from .mesh_accumulation import AccumulatingMemory
from .mesh_accumulation_benchmark import _panels
from .mesh_attention import _delta
from .mesh_benchmark import _rows
from .mesh_capture import CUT
from .mesh_error import ErrorAttention, _pilot
from .mesh_error_benchmark import _live
from .mesh_memory import MeshMemory
from .mesh_selectivity import SelectiveReader, _features
from .mesh_selectivity_benchmark import _observations
from .mesh_selectivity_capture import SEEDS, load


def _schedules():
    schedules = np.zeros((225, 12))
    pairs = tuple(combinations(range(6), 2))
    for row, (left, right) in zip(schedules, product(pairs, repeat=2), strict=True):
        row[2 * np.asarray(left)] = 0.5
        row[2 * np.asarray(right) + 1] = 0.5
    return schedules


def _rank(schedules, scores):
    require(scores.shape == (12,) and np.isfinite(scores).all(), "bounded panel")
    totals = schedules @ scores
    tolerance = 1e-12 * max(1.0, float(abs(totals).max()))
    return totals >= totals.max() - tolerance


def _diagnose(scores, step, effect, target):
    schedules = _schedules()
    # Choose the masks before computing any loss. Ties are never broken by labels.
    chosen = {name: _rank(schedules, order) for name, order in scores.items()}
    norm = float(np.linalg.norm(target))
    require(norm > 1e-12, "silent effect panel")
    # Per-query squared errors suffice for every assignment, no trial refits.
    axes = (1, 2)
    original = np.sum((effect - target) ** 2, axis=axes)
    revised = np.sum((effect + 0.5 * step - target) ** 2, axis=axes)
    losses = np.where(schedules > 0, revised, original).sum(axis=1) / norm**2
    # A looser bound than the fixed schedule: independent gain in [0,1]
    # for every query, even if the answer is known only after measurement.
    energy = np.sum(step * step, axis=axes)
    dot = np.sum(step * (target - effect), axis=axes)
    gain = np.clip(
        np.divide(dot, energy, out=np.zeros_like(dot), where=energy > 0), 0.0, 1.0
    )
    best = effect + gain[:, None, None] * step
    floor = float(np.linalg.norm(best - target) / norm)
    require(floor <= float(np.sqrt(losses.min())) + 1e-10, "inconsistent oracle")

    methods = {}
    for name, mask in chosen.items():
        mean = float(losses[mask].mean())
        methods[name] = {
            "tied_maxima": int(mask.sum()),
            "error": float(np.sqrt(mean)),
            "no_worse": int((losses <= mean + 1e-12 * float(losses.max())).sum()),
            "range": [float(scores[name].min()), float(scores[name].max())],
        }
    return {
        "assignments": len(schedules),
        "frozen_error": float(np.sqrt(original.sum()) / norm),
        "random_rms": float(np.sqrt(losses.mean())),
        "oracle_error": float(np.sqrt(losses.min())),
        "independent_gain_floor": floor,
        "independent_gain_positive": int((gain > 0).sum()),
        "max_error": float(np.sqrt(losses.max())),
        "half_step_helped": int((revised < original).sum()),
        "half_step_harmed": int((revised > original).sum()),
        "ranked": methods,
    }


def _geometry(errors, effect, target):
    """Post-trial capacity of the eight measured residuals, not an estimator.

    Enumerate all faces of conv(0, r_1, ..., r_n) in the small SVD basis.
    An optimal point lies on a face whose affine projection is feasible.
    A dependent face can always be represented by a smaller subset.
    """
    require(0 < len(errors) <= 8, "eight-support audit only")
    norm = float(np.linalg.norm(target))
    require(norm > 1e-12, "silent effect panel")
    residual = (target - effect).reshape(len(target), -1)
    matrix = errors.reshape(len(errors), -1)
    left, singular, axes = np.linalg.svd(matrix, full_matrices=False)
    rank = int(
        np.count_nonzero(
            singular > singular[0] * max(matrix.shape) * np.finfo(float).eps
        )
    )
    basis = axes[:rank].T
    query = residual @ basis
    outside = float(np.linalg.norm(residual - query @ basis.T))
    points = np.vstack((np.zeros(rank), matrix @ basis))
    best = np.sum(query**2, axis=1)
    projection = np.zeros_like(query)
    for count in range(1, rank + 2):
        for face in combinations(range(len(points)), count):
            vertices = points[list(face)]
            if count == 1:
                loss = np.sum((query - vertices[0]) ** 2, axis=1)
                projection[loss < best] = vertices[0]
                best = np.minimum(best, loss)
                continue
            edges = vertices[1:] - vertices[0]
            c, _, dim, _ = np.linalg.lstsq(edges.T, (query - vertices[0]).T, rcond=None)
            if dim < count - 1:
                continue
            weights = np.column_stack((1.0 - c.sum(axis=0), c.T))
            valid = np.all(weights >= -1e-12, axis=1)
            w = np.maximum(0.0, weights[valid])
            w /= w.sum(axis=1, keepdims=True)
            candidate = w @ vertices
            loss = np.sum((query[valid] - candidate) ** 2, axis=1)
            better = loss < best[valid]
            projection[np.flatnonzero(valid)[better]] = candidate[better]
            best[valid] = np.minimum(best[valid], loss)
    # At a projection, no vertex gives a positive first-order improvement.
    gap = np.einsum("nd,nkd->nk", query - projection, points - projection[:, None])
    bound = float(2 * np.maximum(gap.max(axis=1), 0).sum() / norm**2)
    require(bound < 1e-8, "unverified convex projection")
    signed = (query / singular[:rank]) @ left[:, :rank].T
    return {
        "convex_squared_gap_bound": bound,
        "max_signed_l1": float(np.abs(signed).sum(axis=1).max()),
        "residual_rank": rank,
        "convex_floor": float(np.sqrt(outside**2 + best.sum()) / norm),
        "span_floor": outside / norm,
    }


def evaluate(data, meta):
    split, sources, groups = _panels(data, meta, tune=12, transfer=12)
    owner = meta["owner"]
    base = MeshMemory(owner, 256, CUT, 5, rms=True)
    gen = base.revise(_rows(data, meta), expected=base.generation)
    reader = ErrorAttention(base, owner, CUT, expected=gen)
    memory = AccumulatingMemory(reader)
    anchors, tuning = (
        _observations(p, split[p], sources[p], groups[p], owner)
        for p in ("support", "tune")
    )
    for i in range(0, len(anchors), 4):
        memory.revise(anchors[i : i + 4], expected=memory.generation)
    selector = SelectiveReader(memory, tuning, expected=memory.generation)
    panel = split["transfer"]
    outputs, _ = _live(
        reader, owner, gen, panel[:, 0, :2].copy(), sources["transfer"], meta["probe"]
    )
    keys, frozen = _pilot(reader, outputs)
    x, step = _features(memory._state, keys, frozen)

    def raw(rule, features):
        coef = rule.coefficients
        return coef[0] + features @ coef[1:]

    scores = {
        "selective": raw(selector._rule, x),
        "without_stability": raw(selector._ablated, x[:, 1:]),
        "stability": x[:, 0],
    }
    effect, target = _delta(frozen), _delta(panel[:, :, 2:])
    diagnostic = _diagnose(scores, step, effect, target)
    geometry = _geometry(memory._state.errors, effect, target)
    require(
        geometry["convex_floor"] <= diagnostic["independent_gain_floor"] + 1e-10,
        "inconsistent geometry bound",
    )
    return {
        "seed": meta["seed"],
        "mesh_sha": meta["mesh_sha"],
        **diagnostic,
        **geometry,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    reports, owners = [], set()
    for seed in SEEDS:
        data, meta = load(args.traces / f"mesh-{seed}.npz")
        require(meta["seed"] == seed and meta["owner"] not in owners, "owner mismatch")
        owners.add(meta["owner"])
        reports.append(evaluate(data, meta))
    args.out.write_text(
        json.dumps(reports, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

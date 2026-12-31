"""HKB-09: detached, reversible effect updates under frozen sensing.

One topic supplies two paired observations, never a scored query. No corrected
prediction is admitted as a forecast or stored as a measured response.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .contract import encode, require
from .mesh_attention import _delta, _frozen, _pin
from .mesh_benchmark import _rows, _scores, _split
from .mesh_capture import CUT, MODES, digest
from .mesh_error import ErrorAttention, _Sample
from .mesh_error_benchmark import _live
from .mesh_error_capture import SEEDS, load
from .mesh_memory import MeshMemory, Witness

CONTROLS = ("unchanged", "mean", "nearest")


def _project(keys, query):
    """Least-squares projection onto a closed segment, including collapsed keys."""
    direction = keys[1] - keys[0]
    energy = float(direction @ direction)
    if energy <= 1e-12:
        return np.full(len(query), 0.5)
    return np.clip((query - keys[0]) @ direction / energy, 0.0, 1.0)


def _pilot(reader, outputs):
    """Use only the first eight blocks for addressing, even on an extension."""
    model = reader._model
    indices = list(model.routes[0])
    center = model.policy.center[indices]
    scale = np.maximum(model.policy.x[:, indices].std(0), 1e-6)
    keys, forecasts = [], []
    for out in outputs:
        idx, values = zip(*out.measured, strict=True)
        require(list(idx[:8]) == indices, "pilot mismatch")
        keys.append(((np.asarray(values[:8]) - center) / scale).ravel())
        forecasts.append(model.decode(_Sample(list(idx), values))[0])
    return _frozen(np.stack(keys)), _frozen(np.stack(forecasts))


class _EffectMemory:
    """One bounded shadow update. No handles to test responses or reader weights."""

    def __init__(self, owner, generation):
        self._scope = owner, generation
        self._epoch = 0
        self._entry = None

    def acquire(self, scope, keys, baseline, observations):
        require(scope == self._scope and self._entry is None, "scope or conflict")
        require(
            keys.shape == (2, 64) and baseline.shape == (2, 2, 5, 256)
            and len(observations) == 4 and np.isfinite(keys).all()
            and np.isfinite(baseline).all(),
            "two support pairs",
        )
        for j, w in enumerate(observations):
            require(
                type(w) is Witness and w.owner == scope[0] and w.cut == CUT
                and w.context == MODES[j % 2] and w.partition == "support"
                and w.shape == (7, 256) and np.isfinite(w.array()).all(),
                "external paired support",
            )
        a, b, c, d = observations
        require(
            a.source == b.source != c.source == d.source
            and a.group == b.group == c.group == d.group
            and np.array_equal(a.array()[:2], b.array()[:2])
            and np.array_equal(c.array()[:2], d.array()[:2]),
            "unpaired support",
        )
        measured = np.stack([w.array()[2:] for w in observations]).reshape(baseline.shape)
        errors = _frozen(_delta(measured) - _delta(baseline))
        receipt = _pin([
            scope, self._epoch, [w.receipt() for w in observations],
            digest(keys), digest(errors),
        ])
        self._entry = receipt, _frozen(keys), errors
        return receipt

    def read(self, scope, query, baseline, *, expected, mode="segment"):
        require(scope == self._scope, "foreign update")
        require(
            query.shape == (len(query), 64) and baseline.shape == (len(query), 2, 5, 256)
            and np.isfinite(query).all() and np.isfinite(baseline).all(),
            "invalid paired query",
        )
        if self._entry is None:
            require(expected is None, "revoked update")
            return baseline.copy()
        receipt, keys, errors = self._entry
        require(receipt == expected, "stale update")
        alpha = _project(keys, query)
        if mode == "mean":
            alpha.fill(0.5)
        elif mode == "nearest":
            alpha = np.where(alpha == 0.5, 0.5, (alpha > 0.5).astype(float))
        elif mode == "swapped":
            alpha = 1 - alpha
        else:
            require(mode == "segment", "unknown projection")
        pair = baseline.copy()
        pair[:, 0] += errors[0] + alpha[:, None, None] * (errors[1] - errors[0])
        return pair

    def allocation(self):
        """Canonical state size, excluding the existing reader and object headers."""
        if self._entry is None:
            return 0, len(encode([self._scope, self._epoch, None]))
        receipt, keys, errors = self._entry
        return keys.nbytes + errors.nbytes, len(encode([self._scope, self._epoch, receipt]))

    def revoke(self, receipt):
        require(self._entry is not None and receipt == self._entry[0], "stale update")
        self._entry = None
        self._epoch += 1


def _folds(scope, keys, forecasts, topics, observed):
    """Form labels are available only to the privileged offline comparator."""
    memory = _EffectMemory(*scope)
    results = {k: [] for k in (*CONTROLS, "segment", "swapped", "known_form")}
    targets, interior, restored = [], 0, 0
    sizes = []
    for start in range(0, len(keys), 2):
        support = slice(start, start + 2)
        held = np.flatnonzero(topics != topics[start])
        require(len(held) == len(keys) - 2, "topic leakage")
        query, baseline = keys[held], forecasts[held]
        before = memory.read(scope, query, baseline, expected=None)
        receipt = memory.acquire(
            scope, keys[support], forecasts[support], observed[support].ravel()
        )
        sizes.append(memory.allocation())
        results["unchanged"].append(before)
        for mode in ("mean", "nearest", "segment", "swapped"):
            pair = memory.read(scope, query, baseline, expected=receipt, mode=mode)
            require(np.array_equal(pair[:, 1], before[:, 1]), "changed withdrawal")
            results[mode].append(pair)
        alpha = _project(keys[support], query)
        interior += int(((alpha > 0) & (alpha < 1)).sum())
        # Privileged comparator uses template slots. No template enters read().
        by_form = baseline.copy()
        pairs = np.stack([[w.array()[2:] for w in pair] for pair in observed[support]])
        by_form[:, 0] += (_delta(pairs) - _delta(forecasts[support]))[held % 2]
        results["known_form"].append(by_form)
        memory.revoke(receipt)
        after = memory.read(scope, query, baseline, expected=None)
        require(np.array_equal(after, before), "failed restoration")
        restored += len(held)
        # Scoring only. No value obtained here feeds back into the next fold.
        targets.extend([[w.array()[2:] for w in pair] for pair in observed[held]])
    truth = np.stack(targets)
    predictions = {k: np.concatenate(v) for k, v in results.items()}
    scores = {k: _scores(p, truth) for k, p in predictions.items()}
    measured = _delta(truth)

    def loss_by_support(k):
        x = (_delta(predictions[k]) - measured).reshape(len(sizes), -1)
        return np.linalg.norm(x, axis=1)

    def correct(k):
        return np.sum(_delta(predictions[k]) * measured, axis=(1, 2)) > 1e-10

    prior, updated = correct("unchanged"), correct("segment")
    best = min(scores[k]["effect_error"] or 0.0 for k in CONTROLS)
    gain = None if best == 0 else 1 - scores["segment"]["effect_error"] / best
    return {
        "scores": scores,
        "relative_gain": gain,
        "pass": gain is not None and gain >= 0.05,
        "folds": len(topics) // 2,
        "unique_queries": len(keys),
        "corrected": int((~prior & updated).sum()),
        "lost_correct": int((prior & ~updated).sum()),
        "improved_folds": {
            k: int((loss_by_support("segment") < loss_by_support(k)).sum())
            for k in CONTROLS
        },
        "payload_bytes": max(v for v, _ in sizes),
        "metadata_bytes": max(v for _, v in sizes),
        "interior": interior,
        "restored": restored,
    }


def evaluate(data, meta):
    parts, overlaps = _split(data, meta)
    require(
        all(
            v["repeated_prefixes"] == v["seen_in_previous"] == 0
            and 2 * v["distinct_prefixes"] == v["rows"]
            for v in overlaps.values()
        ),
        "repeated observations",
    )
    owner = meta["owner"]
    base = MeshMemory(owner, 256, CUT, 5, rms=True)
    gen = base.revise(_rows(data, meta), expected=base.generation)
    reader = ErrorAttention(base, owner, CUT, expected=gen)
    held = [w for w in meta["witnesses"] if w["partition"] == "test"]
    topics = np.array([w["topic"] for w in held[::2]])
    require(
        len(topics) == 16 and np.array_equal(topics[::2], topics[1::2])
        and len(set(topics)) == 8,
        "held topics",
    )
    panel = parts["test"]
    sources = [w["prompt_sha"] for w in held[::2]]
    require(len(set(sources)) == len(sources), "duplicated source")
    outputs, _ = _live(reader, owner, gen, panel[:, 0, :2].copy(), sources, meta["probe"])
    keys, forecasts = _pilot(reader, outputs)
    observations = np.array([
        Witness.measured(owner, w["mode"], w["prompt_sha"], w["topic"], "support", CUT, v)
        for w, v in zip(held, panel.reshape(-1, 7, 256), strict=True)
    ], dtype=object).reshape(-1, 2)
    result = _folds((owner, gen), keys, forecasts, topics, observations)
    require(reader.current() and gen == base.generation, "frozen reader drift")
    return {"seed": meta["seed"], "mesh_sha": meta["mesh_sha"], **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    reports = []
    for seed in SEEDS:
        data, meta = load(args.traces / f"mesh-{seed}.npz")
        require(meta["seed"] == seed, "seed mismatch")
        reports.append(evaluate(data, meta))
    args.out.write_text(
        json.dumps(reports, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

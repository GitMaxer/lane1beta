"""HKB-13 post-trial contrast. Keep addresses fixed, remove extrapolation.

Both forecasts are diagnostics. No result or held outcome is used by a reader.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .contract import require
from .mesh_accumulation_benchmark import _panels
from .mesh_admission import verified_reader
from .mesh_attention import _delta
from .mesh_benchmark import _rows, _scores
from .mesh_capture import CUT, digest
from .mesh_memory import MeshMemory
from .mesh_retention_benchmark import HELD, _open
from .mesh_retention_capture import SEEDS, load
from .mesh_retention_stream import RetentionStream
from .mesh_selectivity_benchmark import _observations


def _separate(model, keys, raw):
    """full - local = (c - w @ C) @ B, with one shared address computation."""
    full, _, weights = model._predict(keys, raw)
    state, prior = model._memory._state, model._prior
    codes = np.vstack(
        [prior.code(k[None], b[None]) for k, b in zip(keys, raw, strict=True)]
    )
    local = raw.copy()
    local[:, 0] += np.tensordot(weights, state.errors, axes=1)
    extra = (codes - weights @ model._codes) @ prior.basis
    require(
        np.array_equal(local[:, 1], full[:, 1])
        and np.allclose(
            local[:, 0] + extra.reshape(local[:, 0].shape),
            full[:, 0],
            rtol=0,
            atol=1e-12,
        ),
        "extrapolation decomposition",
    )
    return raw, local, full


def _contrast(raw, local, full, truth):
    """Squared relative error increase = energy of added term - alignment credit."""
    target = _delta(truth)
    remaining = target - _delta(local)
    extra = _delta(full) - _delta(local)
    norm = float(np.sum(target**2))
    require(norm > 1e-24, "silent effect panel")
    energy = float(np.sum(extra**2)) / norm
    credit = float(2 * np.sum(remaining * extra)) / norm
    scores = {
        label: _scores(pred, truth)
        for label, pred in (("fixed", raw), ("local", local), ("full", full))
    }
    cost = scores["full"]["effect_error"] ** 2 - scores["local"]["effect_error"] ** 2
    require(np.isclose(cost, energy - credit, rtol=1e-10, atol=1e-14), "error split")
    changes = np.sum((remaining - extra) ** 2 - remaining**2, axis=(1, 2))
    return {
        "pairs": len(target),
        "scores": scores,
        "extra_energy": energy,
        "alignment_credit": credit,
        "extra_cost": cost,
        "helped": int((changes < 0).sum()),
        "harmed": int((changes > 0).sum()),
        "unchanged": int((changes == 0).sum()),
    }


def evaluate(data, meta):
    split, sources, groups = _panels(data, meta, tune=12, transfer=12, verify=8)
    owner = meta["owner"]
    base = MeshMemory(owner, 256, CUT, 5, rms=True)
    gen = base.revise(_rows(data, meta), expected=base.generation)
    anchors, tuning, verification = (
        _observations(p, split[p], sources[p], groups[p], owner)
        for p in ("support", "tune", "verify")
    )
    reader = verified_reader(base, owner, CUT, verification, expected=gen)
    stream = RetentionStream(reader, tuning)
    for i in range(0, len(anchors), 4):
        stream.revise(
            anchors[i : i + 4], verification=verification, expected=stream.generation
        )
    model = stream.reader
    panels = ("verify", *HELD)
    prefixes = {p: split[p][:, 0, :2].copy() for p in ("support", *panels)}
    _, opened = _open(reader, prefixes, sources, meta["probe"])
    predictions = {p: _separate(model, *opened[p]) for p in prefixes}
    reference = _delta(split["support"][:, :, 2:])
    errors = [
        float(np.max(np.abs(_delta(pred) - reference)))
        for pred in predictions["support"][1:]
    ]
    require(max(errors) <= 1e-9 and stream.current(), "support drift")
    return {
        "seed": meta["seed"],
        "mesh_sha": meta["mesh_sha"],
        "prediction_sha": digest(np.concatenate([predictions[p][2] for p in HELD])),
        "support_max_error": {"local": errors[0], "full": errors[1]},
        **{p: _contrast(*predictions[p], split[p][:, :, 2:]) for p in panels},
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

"""Read-only decoding of a single role bit from pinned Blue03J Mesh trajectories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .geometry import Classifier, Code, unit
from .schema import Profile

BASE = Path(__file__).resolve().parents[1]


def coordinates(fit, test):
    """Fit-only PCA on the five observed frames. Zero-pad to the UKC width."""
    x = np.stack([e.state.ravel() for e in fit])
    origin = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - origin, full_matrices=False)
    rank = min(64, int((s > 1e-10).sum()))
    directions = vt[:rank]

    def project(e):
        v = (e.state.ravel() - origin) @ directions.T
        return unit(np.pad(v, (0, 64 - rank)))

    return np.stack(list(map(project, fit))), np.stack(list(map(project, test))), rank


def run_fold(fit, test, disjoint):
    from trajectory import _validate

    _validate(fit, test, group_disjoint=disjoint)
    x, q, rank = coordinates(fit, test)
    label = np.array([int(e.role == "giver") for e in fit])

    def predict(y):
        model = Classifier(
            Code(z, Profile({"agent": int(v)}, confidence=1))
            for z, v in zip(x, y, strict=True)
        )
        return np.array(
            [dict(model.predict(v).categories).get("agent", 0.5) for v in q]
        )

    guesses = {
        "ridge": predict(label),
        "nearest": label[(q @ x.T).argmax(axis=1)],
        "centroid": (
            q @ np.stack([unit(x[label == i].mean(0)) for i in (0, 1)]).T
        ).argmax(axis=1),
        "permuted_fit": predict(np.random.default_rng(411).permutation(label)),
    }
    truth = np.array([int(e.role == "giver") for e in test])
    scores = {}
    for model, p in guesses.items():
        scores[model] = {
            "correct": int(((p - 0.5) * (truth - 0.5) > 0).sum()),
            "ties": int((p == 0.5).sum()),
        }
    return {
        "train": len(fit),
        "n": len(test),
        "positives": int(truth.sum()),
        "rank": rank,
        "scores": scores,
        "rows": [
            dict(
                document=e.document,
                role=e.role,
                **{k: round(float(v[i]), 8) for k, v in guesses.items()},
            )
            for i, e in enumerate(test)
        ],
    }


def probe(root):
    sys.path.insert(0, str(BASE / "native_trajectory"))
    from blue_archive import PINS, load

    result = {}
    for mode in PINS:
        episodes, source = load(root, mode)
        groups = sorted({e.group for e in episodes})

        def split(templates, group=None, dataset=episodes):
            return tuple(
                e
                for e in dataset
                if e.template in templates and (group is None or group == e.group)
            )

        folds = {"new_wrapper": run_fold(split((0, 1)), split((2,)), False)}
        for i, g in enumerate(groups):
            folds[f"new_pair_{i}"] = run_fold(
                split((0, 1), g), split((2,), groups[1 - i]), True
            )
        result[mode] = {"source": source, "folds": folds}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE / "blue_path_native")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = probe(args.root)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    for mode, data in result.items():
        for name, row in data["folds"].items():
            print(mode, name, row["n"], row["scores"])

"""Observationally identical worlds that differ outside intervention coverage."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256

import numpy as np

from . import Change, EvolvingGraph, Trial
from .geometry import unit
from .law_probe import AB, EVIDENCE, _world

SEEDS = (7603, 7621, 7643, 7669, 7681, 7699)


def _partial(world, seed):
    rng = np.random.default_rng(seed)
    actions = (Change("omit", 0), Change("omit", 1))
    inputs = rng.normal(size=(68, 6))
    inputs[:44, 3:] = 0
    inputs[44:, :3] = 0

    def trial(i, z):
        return Trial(
            f"test{i}",
            z @ world.basis,
            world.outcome(z, AB),
            tuple((a, world.outcome(z, AB, a)) for a in actions)
            if 12 <= i < 20
            else (),
        )

    rows = tuple(trial(i, z) for i, z in enumerate(inputs[:20]))
    return rows[:12], rows[12:], inputs[20:]


def _changed(world):
    flip = np.diag([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
    return replace(world, truth=(flip @ world.truth[0], *world.truth[1:]))


def evaluate():
    decisions = []
    records = defaultdict(list)
    for seed in SEEDS:
        w = _world(seed)
        lab = EvolvingGraph(*w.batches).law_space(2)
        for name, env in (("normal", w), ("changed", _changed(w))):
            facts, probes, held = _partial(env, seed + 1)
            verdict = lab.verify(facts, probes)
            decisions.append(
                {
                    "seed": seed,
                    "world": name,
                    "status": verdict.status,
                    "path": verdict.path,
                }
            )
            for case, states, a in (
                ("in", held[:24], None),
                ("out", held[24:], None),
                ("swap", held[:24], Change("swap", 0)),
            ):
                for z in states:
                    x = unit(z @ w.basis)
                    y = unit(env.outcome(z, AB, a))
                    old = None
                    if verdict.path:
                        old = lab._apply(
                            a.rewrite(verdict.path) if a else verdict.path, x
                        )
                    guarded = verdict.predict(x, a)
                    for arm, pred in (("original", old), ("guarded", guarded.vector)):
                        records[f"{name}/{case}/{arm}"].append(
                            {
                                "seed": seed,
                                "loss": round(
                                    float(
                                        np.sum(((x if pred is None else pred) - y) ** 2)
                                    ),
                                    12,
                                ),
                                "status": guarded.status
                                if arm == "guarded"
                                else ("refused" if old is None else "forecast"),
                            }
                        )
    summary = {}
    for key, rows in records.items():
        scores = [r["loss"] for r in rows if r["status"] == "forecast"]
        summary[key] = {
            "n": len(rows),
            "statuses": Counter(r["status"] for r in rows),
            "mse_issued": round(float(np.mean(scores)), 9) if scores else None,
            "mse_with_persistence": round(float(np.mean([r["loss"] for r in rows])), 9),
        }
    raw = json.dumps(
        {"decisions": decisions, "records": records},
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return {
        "seeds": list(SEEDS),
        "summary": summary,
        "sha256": sha256(raw).hexdigest(),
        "decisions": Counter(r["status"] for r in decisions),
    }


if __name__ == "__main__":
    report = evaluate()
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if report != json.loads(
        EVIDENCE.with_name("coverage.json").read_text(encoding="utf-8")
    ):
        raise SystemExit("Coverage replay differs")

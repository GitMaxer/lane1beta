"""Reopen a composition with limited additional evidence after a domain refusal."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np

from . import Change, EvolvingGraph, Trial
from .coverage_probe import _changed, _partial
from .law_probe import AB, EVIDENCE, _world

SEEDS = (7703, 7723, 7753, 7771, 7789, 7817)


def _pool(seed):
    rng = np.random.default_rng(seed)
    states = rng.normal(size=(128, 6))
    states[:104, 3:] = 0
    states[104:, :3] = 0
    return rng.permutation(states)


def _observe(env, pool, indices):
    extra = []
    for j, i in enumerate(indices):
        z = pool[i]
        actions = () if j < 8 else (Change("omit", 0), Change("omit", 1))
        extra.append(
            Trial(
                f"new{i}",
                z @ env.basis,
                env.outcome(z, AB),
                tuple((a, env.outcome(z, AB, a)) for a in actions),
            )
        )
    return tuple(extra[:8]), tuple(extra[8:])


def evaluate():
    records = defaultdict(list)
    for seed in SEEDS:
        w = _world(seed)
        lab = EvolvingGraph(*w.batches).law_space(2)
        pool = _pool(seed + 2)
        for name, env in (("normal", w), ("changed", _changed(w))):
            facts, probes, held = _partial(env, seed + 1)
            verdict = lab.verify(facts, probes)
            active = verdict.suggest_inputs(tuple(pool @ w.basis), 16)
            for model, chosen in (("first", tuple(range(16))), ("active", active)):
                endpoints, paired = _observe(env, pool, chosen)
                revised = lab.verify(facts + endpoints, probes + paired)
                for case, states, a in (
                    ("in", held[:24], None),
                    ("out", held[24:], None),
                    ("swap", held[:24], Change("swap", 0)),
                ):
                    outputs = []
                    for z in states:
                        result = revised.predict(z @ env.basis, a)
                        y = env.outcome(z, AB, a)
                        loss = (
                            None
                            if result.vector is None
                            else round(
                                float(
                                    np.sum((result.vector - y / np.linalg.norm(y)) ** 2)
                                ),
                                12,
                            )
                        )
                        outputs.append({"status": result.status, "loss": loss})
                    records[f"{name}/{case}/{model}"].append(
                        {
                            "seed": seed,
                            "chosen": chosen,
                            "initial": verdict.status,
                            "revised": revised.status,
                            "outputs": outputs,
                        }
                    )
    raw = json.dumps(
        records, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()
    report = {"seeds": list(SEEDS), "summary": {}, "sha256": sha256(raw).hexdigest()}
    for key, rows in records.items():
        answers = [o for r in rows for o in r["outputs"]]
        issued = [o["loss"] for o in answers if o["loss"] is not None]
        report["summary"][key] = {
            "outcomes": Counter(o["status"] for o in answers),
            "initial": Counter(r["initial"] for r in rows),
            "revised": Counter(r["revised"] for r in rows),
            "queries": sum(len(r["chosen"]) for r in rows),
            "mse_issued": round(float(np.mean(issued)), 9) if issued else None,
            "n": len(answers),
        }
    return report


if __name__ == "__main__":
    report = evaluate()
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if report != json.loads(
        EVIDENCE.with_name("recheck.json").read_text(encoding="utf-8")
    ):
        raise SystemExit("Recheck replay differs")

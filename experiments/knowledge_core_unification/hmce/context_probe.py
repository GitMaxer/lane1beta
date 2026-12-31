"""Law revision on the previous failed cases and independent, mixed contexts."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import Change, EvolvingGraph, Trial
from .coverage_probe import _changed, _partial
from .geometry import unit
from .law_probe import AB, CD, _world
from .recheck_probe import SEEDS as PREVIOUS
from .recheck_probe import _observe, _pool

SEEDS = (8101, 8111, 8123, 8147, 8161, 8179)
EVIDENCE = Path(__file__).with_name("evidence") / "context.json"


@dataclass(frozen=True)
class Case:
    initial: tuple
    update: tuple
    familiar: tuple
    novel: tuple


def _changed_at(word, i):
    return word[:i] + (4,) + word[i + 1 :]


def _trial(env, z, word, key, paired=False, held=False, rng=None):
    changes = tuple(Change("omit", j) for j in range(len(word))) if paired else ()
    if held:
        changes += tuple(Change("swap", j) for j in range(len(word) - 1))

    def outcome(action=None):
        y = unit(env.outcome(z, word, action))
        return y if rng is None else y + rng.normal(0, 0.0004, 64)

    return Trial(key, z @ env.basis, outcome(), tuple((a, outcome(a)) for a in changes))


def _previous(w, lab, seed, changed):
    env = _changed(w) if changed else w
    facts, probes, held = _partial(env, seed + 1)
    pool = _pool(seed + 2)
    selected = lab.verify(facts, probes).suggest_inputs(tuple(pool @ w.basis), 16)
    extra = _observe(env, pool, selected)
    targets = tuple(_trial(env, z, AB, f"h{i}", True, True) for i, z in enumerate(held))
    return Case((facts, probes), extra, targets[:24], targets[24:])


def _mixed(w, seed, pos=0, mode="position", *, axis=1):
    """The leading axis is invisible to the learner. Both signs occur in each context."""
    rng = np.random.default_rng((seed, axis, 221))
    axes = rng.permutation(6)
    if axis != 1:
        axes = np.random.default_rng((seed, 1, 221)).permutation(6)
    word = AB if mode == "equivalent" else AB + AB
    changed = CD if mode == "equivalent" else _changed_at(word, pos)
    if mode == "stable":
        changed = word
    counter = 0

    def rows(n, group, path, paired=False, held=False):
        nonlocal counter
        out = []
        for i in range(n):
            z = rng.normal(0, 0.12, 6)
            z[axes[group]] = 1 if i % 2 else -1
            counter += 1
            out.append(_trial(w, z, path, f"r{axis}-{counter}", paired, held, rng))
        return tuple(out)

    def mix(rows, prefix):
        return tuple(
            replace(rows[i], group=f"{prefix}{axis}-{j}")
            for j, i in enumerate(rng.permutation(len(rows)))
        )

    initial = rows(24, 0, word), rows(16, 0, word, True)
    key = 0 if mode == "inseparable" else axis
    paired = mode == "equivalent"
    facts = mix(rows(16, 0, word, paired) + rows(24, key, changed, paired), "u")
    old = rows(12, 0, word, True)
    new = rows(16, key, word if mode == "reverse" else changed, True)
    if mode == "shuffle":
        new = tuple(replace(t, branches=new[j - 1].branches) for j, t in enumerate(new))
    review = mix(old + new, "v")
    return Case(
        initial,
        (facts, review),
        rows(24, 0, word, True, True),
        rows(24, key, changed, True, True),
    )


def _blind(rows):
    return tuple(replace(t, branches=()) for t in rows)


def _score(model, held):
    out = []
    for t in held:
        for a, target in ((None, t.after), *t.branches):
            pred = model.predict(t.before, a)
            out.append(
                (
                    t.group,
                    a.kind if a else "factual",
                    a.step if a else None,
                    pred.status,
                    round(
                        float(
                            np.sum(
                                (
                                    (t.before if pred.vector is None else pred.vector)
                                    - target
                                )
                                ** 2
                            )
                        ),
                        12,
                    ),
                )
            )
    return out


def _run(lab, case, seed):
    f, p = case.initial
    extra, review = case.update
    initial = lab.verify(f, p)
    if initial.status != "verified":
        return {"seed": seed, "status": initial.status}
    bank = initial.contexts()
    # The pooled comparator also sees all available interventions.
    combined = lab.verify(
        f + tuple(t for t in extra if not t.branches),
        p + review + tuple(t for t in extra if t.branches),
    )
    decision = bank.evolve(extra, review)
    methods = {"frozen": initial, "pooled": combined, "context": decision.model}
    if not decision.accepted:
        methods["guarded"] = decision
    row = {
        "seed": seed,
        "status": decision.status,
        "pooled": combined.status,
        "conflicts": len(decision.conflicts),
        "checks": decision.checks,
        "variants": len(decision.model.variants),
        "retained": decision.model is bank,
    }
    if any(t.branches for t in extra):
        ablation = bank.evolve(_blind(extra), review)
        methods["endpoints"] = ablation.model
        row["ablation"] = ablation.status
    if decision.status == "split":
        branch = decision.model.variants[-1]
        row.update(position=branch.position, gate=branch.gate.kind, path=branch.path)
    row["scores"] = {
        k: {
            s: _score(model, held)
            for s, held in (("old", case.familiar), ("new", case.novel))
        }
        for k, model in methods.items()
    }
    row["routes"] = {
        k: tuple(decision.model.locate(t.before) for t in held)
        for k, held in (("old", case.familiar), ("new", case.novel))
    }
    return row


def _metrics(scores):
    issued = [v[-1] for v in scores if v[-2] == "forecast"]
    return {
        "n": len(scores),
        "forecast": len(issued),
        "refusals": Counter(v[-2] for v in scores if v[-2] != "forecast"),
        "mse_issued": round(float(np.mean(issued)), 9) if issued else None,
        "mse_all": round(float(np.mean([v[-1] for v in scores])), 9),
    }


def _summary(rows):
    valid = [r for r in rows if "scores" in r]
    result = {
        "tasks": len(rows),
        "statuses": Counter(r["status"] for r in rows),
        "initial_failures": len(rows) - len(valid),
        "pooled": Counter(r["pooled"] for r in valid),
        "rejected_unchanged": sum(r["retained"] for r in valid),
        "gates": Counter(r["gate"] for r in valid if "gate" in r),
        "checks": Counter(status for r in valid for _, status in r["checks"]),
    }
    if not valid:
        return result
    if "expected" in valid[0]:
        result["localized"] = sum(r.get("position") == r["expected"] for r in valid)
    if "ablation" in valid[0]:
        result["ablation"] = Counter(r["ablation"] for r in valid)
    result["routes"] = {
        s: Counter(str(i) for r in valid for i in r["routes"][s])
        for s in ("old", "new")
    }
    result["scores"] = {
        f"{arm}/{side}/{kind}": _metrics(
            [v for r in valid for v in r["scores"][arm][side] if v[1] == kind]
        )
        for arm in valid[0]["scores"]
        for side in ("old", "new")
        for kind in ("factual", "omit", "swap")
    }
    return result


def evaluate():
    records = defaultdict(list)
    for seed in PREVIOUS:
        w = _world(seed)
        lab = EvolvingGraph(*w.batches).law_space(2)
        for changed in (False, True):
            name = "changed" if changed else "normal"
            item = _run(lab, _previous(w, lab, seed, changed), seed)
            if changed:
                item["expected"] = 0
            records[name].append(item)
    for seed in SEEDS:
        w = _world(seed)
        graph = EvolvingGraph(*w.batches)
        lab = graph.law_space(4)
        for i in range(4):
            records["position"].append(
                {**_run(lab, _mixed(w, seed, i), seed), "expected": i}
            )
        for name in ("stable", "reverse", "shuffle", "inseparable"):
            records[name].append(_run(lab, _mixed(w, seed, mode=name), seed))
        records["equivalent"].append(
            _run(graph.law_space(2), _mixed(w, seed, mode="equivalent"), seed)
        )
    raw = json.dumps(
        records, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()
    report = {
        "previous": list(PREVIOUS),
        "seeds": list(SEEDS),
        "sha256": sha256(raw).hexdigest(),
        "cases": {k: _summary(v) for k, v in records.items()},
    }
    return report, raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report, raw = evaluate()
    if args.out:
        with args.out.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
    if args.check:
        if report != json.loads(EVIDENCE.read_text(encoding="utf-8")):
            raise SystemExit("Context replay differs")
        print("Exact context replay", report["sha256"])
    else:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))

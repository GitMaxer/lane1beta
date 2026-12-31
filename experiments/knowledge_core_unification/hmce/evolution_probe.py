"""Fresh paired tests of category revision and cross-space generalization."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from .concepts import Concept, _bind, _rule
from .discovery import Trace, independent
from .evolution import EvolvingGraph
from .operators import _fit, _pairs
from .space_probe import _data, _pair_counts

SEEDS = (6011, 6029, 6043, 6067, 6089, 6091)
REVISIONS = ("split", "unpredictable", "merge", "conflict")
LAWS = ("shared", "unique", "unseen", "random")
EVIDENCE = Path(__file__).with_name("evidence") / "evolution.json"


def _world(seed, world):
    rng = np.random.default_rng(seed)
    q = np.linalg.qr(rng.normal(size=(64, 64)))[0].T
    laws = [np.linalg.qr(rng.normal(size=(6, 6)))[0] for _ in range(7)]
    if world in ("rotated", "rotated_unseen", "stretch"):
        frames = [np.linalg.qr(rng.normal(size=(6, 6)))[0] for _ in range(7)]
        laws = [
            r @ laws[i if i == 6 and world == "rotated_unseen" else i % 2] @ r.T
            for i, r in enumerate(frames)
        ]
    splits = []
    labels = []
    cases = []
    index = 0
    for part, size in enumerate((96, 48, 64, 96)):
        batch = []
        if world in REVISIONS:
            schedule = rng.permutation(np.arange(size) % 2)
        else:
            schedule = rng.permutation(
                np.repeat(
                    np.arange(7),
                    [36] * 6 + [6] if part == 0 else (16, 16, 32)[part - 1],
                )
            )
        for c in schedule:
            sign = 2 * c - 1
            z = rng.normal(size=6)
            z /= np.linalg.norm(z)
            d = 0.26 * (z @ q[30:36])
            if world in ("split", "unpredictable"):
                dest = c if world == "split" else rng.integers(2)
                signals = (q[0] + d + 0.034 * sign * q[8], q[1 + dest] + d)
                truth = (c if world == "split" else 0, 2 + dest)
            elif world in ("merge", "conflict"):
                signals = (
                    q[0] + d + 0.065 * sign * q[8],
                    q[1] + d + 0.42 * sign * q[8],
                    q[2 + (c if world == "conflict" else 0)] + d + 0.08 * sign * q[8],
                )
                truth = (0, 1 + c, 3 + c) if world == "conflict" else (0, 1, 2)
            else:
                law = (
                    c
                    if world in ("unique", "rotated", "rotated_unseen", "stretch")
                    or (world == "unseen" and c == 6)
                    else c % 2
                )
                if world == "stretch":
                    z[0] *= 2.5
                z2 = laws[law] @ z
                if world == "random":
                    z2 = rng.normal(size=6)
                    z2 /= np.linalg.norm(z2)
                signals = (q[2 * c] + d, q[2 * c + 1] + 0.26 * (z2 @ q[30:36]))
                truth = (2 * c, 2 * c + 1)
            batch.append(
                Trace(
                    str(index), tuple(x + 0.0005 * rng.normal(size=64) for x in signals)
                )
            )
            index += 1
            if part == 3:
                labels.append(truth)
                cases.append(int(c))
        splits.append(tuple(batch))
    independent(*splits)
    return (*splits, np.array(labels), cases)


def _ec(seed, world, k):
    fit, cal, remaining, labels, ood = _data(seed, world, k, extra=96)
    hold, review = remaining[:96], remaining[96:]
    independent(fit, cal, review, hold)
    return fit, cal, review, hold, labels[144:240], ood


def _error(v, y):
    return round(float(np.sum((v - y) ** 2)), 10)


def _measure(graph, hold, labels, ood):
    ids = {k: i for i, k in enumerate(graph.book.spaces)}
    codes = np.array(
        [ids.get(graph.locate(x).key, -1) for t in hold for x in t.signals]
    )
    equal = (codes[:, None] == codes[None, :]) & (codes[:, None] >= 0)
    steps = {}
    for n in range(1, len(hold[0].signals)):
        losses = []
        for t in hold:
            for x, y in zip(t.signals, t.signals[n:]):
                p = graph.predict(x, n)
                losses.append(
                    (p.status, _error(x if p.vector is None else p.vector, y))
                )
        steps[str(n)] = losses
    return {
        "spaces": len(ids),
        "pairs": _pair_counts(labels.ravel(), equal),
        "assigned": int((codes >= 0).sum()),
        "n": len(codes),
        "ood": len(ood),
        "false_accept": sum(graph.locate(x).key is not None for x in ood),
        "trials": [asdict(t) for t in graph.trials],
        "links": dict(Counter(e.status for e in graph.links.values())),
        "limits": [graph.initial.limited, graph.limited, graph.donor_limit],
        "unconfirmed": graph.initial.provisional,
        "steps": steps,
    }


def revision(seed, world, k=None, *, refinement=False):
    if k:
        fit, cal, review, hold, labels, ood = _ec(seed, world, k)
    else:
        fit, cal, review, hold, labels, _ = _world(seed, world)
        ood = ()
    policies = (
        {"evolve": (True, False), "compact": (True, True)}
        if refinement
        else {"fixed": (False, False), "evolve": (True, False)}
    )
    return {
        arm: _measure(
            EvolvingGraph(
                fit, cal, review, revise=flag, abstract=False, compact=compact
            ),
            hold,
            labels,
            ood,
        )
        for arm, (flag, compact) in policies.items()
    }


def analogy(seed, world):
    fit, cal, review, hold, _, cases = _world(seed, world)
    a = EvolvingGraph(fit, cal, review, revise=False, abstract=False)
    b = EvolvingGraph(fit, cal, review, revise=False, invariant=False)
    train = _pairs(b.book, fit)
    assigned = {s: i for i, c in enumerate(b.concepts) for s in c.members}
    # Evaluate all pairs of test inputs from distinct abundant source spaces.
    donor = np.array(cases) < 6
    classes = np.array(cases)[donor]
    codes = np.array([assigned.get(b.locate(t.signals[0]).key, -1) for t in hold])[
        donor
    ]
    same = (codes[:, None] == codes[None, :]) & (codes[:, None] >= 0)
    different = classes[:, None] != classes[None, :]
    gold = (classes[:, None] % 2 == classes[None, :] % 2) & (
        world in ("shared", "unseen", "rotated")
    )
    mask = np.triu(different, 1)
    pairs = {
        "tp": int((same & gold & mask).sum()),
        "fp": int((same & ~gold & mask).sum()),
        "fn": int((~same & gold & mask).sum()),
    }
    losses = []
    for t, c in zip(hold, cases, strict=True):
        if c != 6:
            continue
        x, y = t.signals
        key = b.locate(x).key
        rows = train.get(key, [])
        args = {"global": a.global_map.apply(x)}
        if rows and rows[0].target is not None:
            args["center"] = b.book.spaces[rows[0].target].center
            args["local"] = _fit(rows).apply(x)
            other = [r for s, r in train.items() if s != key]
            if other:
                pooled = Concept((), _rule(other), 0.0)
                args["pooled"] = _bind(pooled, rows[0].target, rows).apply(x)
        predictions = [g.predict(x) for g in (a, b)]
        for label, pred in zip(("base", "concept"), predictions, strict=True):
            args[label] = pred.vector if pred.vector is not None else x
        losses.append(
            {
                "status": [p.status for p in predictions],
                "loss": {
                    name: _error(args.get(name, x), y)
                    for name in (
                        "global",
                        "center",
                        "local",
                        "pooled",
                        "base",
                        "concept",
                    )
                },
            }
        )
    return {
        "pairs": pairs,
        "concepts": [{"keys": c.members, "ratio": c.worst_ratio} for c in b.concepts],
        "transfers": len(b.transfers),
        "rejected": dict(Counter(b.rejected.values())),
        "steps": losses,
        "limited": b.donor_limit,
    }


def _sum(rows):
    return dict(sum((Counter(r) for r in rows), Counter()))


def _f1(rows):
    total = _sum(rows)
    tp = total.get("tp", 0)
    denom = 2 * tp + total.get("fp", 0) + total.get("fn", 0)
    return {**total, "f1": round(2 * tp / denom, 6) if denom else None}


def _revision_summary(runs, arm):
    rows = [r[arm] for r in runs]
    trials = [t for r in rows for t in r["trials"]]
    report = {
        "spaces": [r["spaces"] for r in rows],
        "pairs": _f1(r["pairs"] for r in rows),
        **{
            k: sum(r[k] for r in rows)
            for k in ("assigned", "n", "false_accept", "ood", "unconfirmed")
        },
        "limited": sum(any(r["limits"]) for r in rows),
        "edits": dict(Counter(t["kind"] for t in trials if t["status"] == "accepted")),
        "decisions": dict(Counter(t["status"] for t in trials)),
    }
    for hop in rows[0]["steps"]:
        values = [p for r in rows for p in r["steps"][hop]]
        report[hop] = {
            "count": len(values),
            "status": dict(Counter(v[0] for v in values)),
            "mse": round(float(np.mean([v[1] for v in values])), 8),
        }
    return report


def _law_summary(runs):
    values = [v for r in runs for v in r["steps"]]
    return {
        "concepts": [len(r["concepts"]) for r in runs],
        "pairs": _f1(r["pairs"] for r in runs),
        "transfers": sum(r["transfers"] for r in runs),
        "limited": sum(r["limited"] for r in runs),
        "rejected": _sum(r["rejected"] for r in runs),
        "n": len(values),
        "status": [dict(Counter(v["status"][i] for v in values)) for i in (0, 1)],
        "mse": {
            k: round(float(np.mean([v["loss"][k] for v in values])), 8)
            for k in values[0]["loss"]
        },
    }


def evaluate(refinement=False):
    seeds = (6203, 6211, 6229, 6257, 6271, 6287) if refinement else SEEDS
    runs = {}
    summary = {}
    for world in (
        *REVISIONS,
        "ec_090",
        "independent",
        "random_order",
        "diagnostic_5501",
    ):
        settings = (
            [(5501, 8)]
            if world == "diagnostic_5501"
            else [
                (s, k)
                for s in seeds
                for k in (
                    (4, 6, 8)
                    if world == "ec_090"
                    else (None,)
                    if world in REVISIONS
                    else (8,)
                )
            ]
        )
        runs[world] = [
            {
                "seed": s,
                "k": k,
                **revision(
                    s,
                    "ec_090" if world == "diagnostic_5501" else world,
                    k,
                    refinement=refinement,
                ),
            }
            for s, k in settings
        ]
        summary[world] = {
            arm: _revision_summary(runs[world], arm)
            for arm in (("evolve", "compact") if refinement else ("fixed", "evolve"))
        }
        print(world, summary[world], flush=True)
    for world in (*LAWS, "rotated") if refinement else LAWS:
        runs[world] = [{"seed": s, **analogy(s, world)} for s in seeds]
        summary[world] = _law_summary(runs[world])
        print(world, summary[world], flush=True)
    raw = json.dumps(
        runs, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return {
        "seeds": list(seeds),
        "sha256_json": sha256(raw).hexdigest(),
        "summary": summary,
    }, raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--refinement", action="store_true")
    args = parser.parse_args()
    report, raw = evaluate(args.refinement)
    expected = EVIDENCE.with_name("refinement.json") if args.refinement else EVIDENCE
    if args.out:
        with args.out.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
    if report != json.loads(expected.read_text(encoding="utf-8")):
        raise SystemExit("Evolution replay differs")
    print("Exact evolution replay", report["sha256_json"])

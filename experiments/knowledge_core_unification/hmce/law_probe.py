"""Blind composition search in paired, externally simulated worlds. See LAWS.md."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import Change, EvolvingGraph, Trace, Trial
from .geometry import unit

SEEDS = (7103, 7121, 7151, 7177, 7193, 7211)
EVIDENCE = Path(__file__).with_name("evidence") / "laws.json"
AB, CD = (0, 1), (2, 3)


@dataclass(frozen=True)
class World:
    centers: np.ndarray
    basis: np.ndarray
    truth: tuple
    batches: tuple

    def labels(self, graph):
        # Scoring only. Membership and order come from discovery.
        labels = {graph.locate(x).key: i % 4 for i, x in enumerate(self.centers[::2])}
        return tuple(
            labels.get(c.members[0])
            if len({labels.get(k) for k in c.members}) == 1
            else None
            for c in graph.concepts
        )

    def outcome(self, z, word, change=None):
        # Independent simulator: never invoke the learner's rewrite or matrices.
        order = list(range(len(word)))
        if change is not None:
            i = change.step
            if change.kind == "omit":
                del order[i]
            else:
                order[i : i + 2] = [i + 1, i]
        for j in order:
            z = z @ self.truth[word[j]]
        return z @ self.basis

    def challenge(self, seed, word, mode="normal"):
        rng = np.random.default_rng(seed)
        changes = tuple(Change("omit", j) for j in range(len(word)))
        swaps = tuple(Change("swap", j) for j in range(len(word) - 1))

        def batch(prefix, n, actions):
            states = rng.normal(size=(n, 6))
            rows = []
            for j, z in enumerate(states):
                y = self.outcome(z, word)
                source = states[j - 1] if mode == "shuffled" else z
                branches = tuple(
                    (a, y if mode == "inactive" else self.outcome(source, word, a))
                    for a in actions
                )
                rows.append(Trial(f"{prefix}{j}", z @ self.basis, y, branches))
            return tuple(rows)

        return (
            batch("f", 12, ()),
            batch("p", 8, changes),
            batch("h", 24, changes + swaps),
        )


def _world(seed):
    rng = np.random.default_rng(seed)
    q = np.linalg.qr(rng.normal(size=(64, 64)))[0].T
    centers, basis = q[:16], q[30:36]
    a, b, c, other = (np.linalg.qr(rng.normal(size=(6, 6)))[0] for _ in range(4))
    truth = (a, b, c, c.T @ a @ b, other)

    def donors(prefix, n):
        rows = []
        for j, i in enumerate(rng.permutation(np.repeat(np.arange(8), n))):
            z = rng.normal(size=6)
            z *= 0.26 / np.linalg.norm(z)
            x = centers[2 * i] + z @ basis + rng.normal(0, 0.0005, 64)
            y = (
                centers[2 * i + 1]
                + z @ truth[i % 4] @ basis
                + rng.normal(0, 0.0005, 64)
            )
            rows.append(Trace(f"{prefix}{j}", (x, y)))
        return tuple(rows)

    return World(
        centers,
        basis,
        truth,
        tuple(donors(k, n) for k, n in zip("dcr", (36, 16, 16), strict=True)),
    )


ACTIVE_SEEDS = (7307, 7331, 7351, 7369, 7393, 7411)
CASES = {
    "ordinary2": ((1, 0),),
    "ordinary4": ((0, 2, 1, 3),),
    "equivalent2": (AB, CD),
    "equivalent4": tuple(x + y for x in (AB, CD) for y in (AB, CD)),
    "inactive": (AB, AB + CD),
    "shuffled": (AB, AB + CD),
    "unknown": ((0, 4), AB + (0, 4)),
}


def _name(labels, path):
    return tuple(labels[k] for k in path)


def _best(search):
    return search.candidates[0].path if search.candidates else ()


def _trial(world, lab, labels, seed, case, word, index):
    # Reuse the same inputs across alternative truths within a paired comparison.
    mode = case if case in ("inactive", "shuffled") else "normal"
    facts, probes, held = world.challenge((seed, index), word, mode)
    a = lab.screen(facts)
    extended = lab.screen(facts + tuple(replace(p, branches=()) for p in probes))
    b = lab.verify(facts, probes)
    model_paths = {"A": _best(a), "A20": _best(extended), "B": b.path}
    row = {
        "case": case,
        "seed": seed,
        "truth": word,
        "decisions": {k: _name(labels, v) for k, v in model_paths.items()},
        "statuses": {"A": a.status, "A20": extended.status, "B": b.status},
        "reviews": Counter(r.status for r in b.reviews),
        "candidates": len(a.candidates),
    }
    if case in ("inactive", "shuffled", "unknown"):
        return row
    x = np.stack([r.before for r in facts])
    y = np.stack([r.after for r in facts])
    ridge = np.linalg.solve(x.T @ x + 0.01 * np.eye(64), x.T @ y)
    scores = []
    for t in held:
        direct = unit(t.before @ ridge)
        for action, target in ((None, t.after), *t.branches):
            estimate = {"B": b.predict(t.before, action).vector, "direct": direct}
            for model in ("A", "A20"):
                path = model_paths[model]
                if path and action is not None:
                    path = action.rewrite(path)
                estimate[model] = lab._apply(path, t.before) if path else None
            scores.append(
                {
                    "group": t.group,
                    "kind": action.kind if action else "factual",
                    "step": action.step if action else None,
                    "loss": {
                        k: round(
                            float(
                                np.sum(((t.before if v is None else v) - target) ** 2)
                            ),
                            12,
                        )
                        for k, v in estimate.items()
                    },
                    "refusals": [k for k, v in estimate.items() if v is None],
                }
            )
    row["scores"] = scores
    return row


def _active(world, lab, labels, seed, word, side):
    f, p, _ = world.challenge((seed, side), word)
    result = {"seed": seed, "truth": word}
    for model in ("first", "disagreement"):
        search = lab.screen(f)
        steps = []
        selected = set()
        for i in range(len(word)):
            action = Change("omit", i) if model == "first" else search.suggested
            if action is None or len(search.candidates) < 2:
                break
            selected.add(action)
            batch = tuple(
                replace(t, branches=tuple(r for r in t.branches if r[0] in selected))
                for t in p
            )
            search = lab.narrow(f, batch)
            steps.append({"step": action.step, "remaining": len(search.candidates)})
        result[model] = {
            "steps": steps,
            "status": search.status,
            "identified": len(search.candidates) == 1
            and _name(labels, _best(search)) == word,
        }
    return result


def _summarize(rows):
    summary = {
        "tasks": len(rows),
        "candidates": Counter(str(t["candidates"]) for t in rows),
        "reviews": sum((t["reviews"] for t in rows), Counter()),
        "statuses": {
            k: Counter(t["statuses"][k] for t in rows) for k in ("A", "A20", "B")
        },
        "selected": {
            k: sum(bool(t["decisions"][k]) for t in rows) for k in ("A", "A20", "B")
        },
    }
    if "scores" not in rows[0]:
        return summary
    summary["exact"] = {
        k: sum(t["decisions"][k] == t["truth"] for t in rows) for k in ("A", "A20", "B")
    }
    for kind in ("factual", "omit", "swap"):
        scores = [s for t in rows for s in t["scores"] if s["kind"] == kind]
        summary[kind] = {
            "n": len(scores),
            "refusals": Counter(k for s in scores for k in s["refusals"]),
            "mse": {
                k: round(float(np.mean([s["loss"][k] for s in scores])), 9)
                for k in ("A", "A20", "B", "direct")
            },
        }
    return summary


def _structure(graph, lab, labels):
    return {
        "labels": labels,
        "atoms": len(labels),
        "spaces": len(graph.book.spaces),
        "saturation": graph.initial.saturated,
        "donor_limit": graph.donor_limit,
        "revision_limit": graph.limited,
        "levels": [
            {
                "status": v.status,
                "length": v.length,
                "programs": len(v.programs),
                "classes": len(v.spaces),
                "attempts": v.attempts,
                "incompatible": v.incompatible,
                "equivalent_group": any(
                    {x + y for x in (AB, CD) for y in (AB, CD)}.issubset(
                        {_name(labels, p.path) for p in space.members}
                    )
                    for space in v.spaces
                )
                if v.length == 4
                else None,
            }
            for v in lab.levels.values()
        ],
    }


def evaluate():
    rows = defaultdict(list)
    active = []
    structures = {}
    for seed in (*SEEDS, *ACTIVE_SEEDS):
        w = _world(seed)
        g = EvolvingGraph(*w.batches)
        labs = {n: g.law_space(n) for n in (2, 4)}
        labels = w.labels(g)
        structures[str(seed)] = _structure(g, labs[4], labels)
        if seed in SEEDS:
            for index, (case, words) in enumerate(CASES.items()):
                for word in words:
                    rows[case].append(
                        _trial(w, labs[len(word)], labels, seed, case, word, index)
                    )
        else:
            for pair in (AB, CD):
                for side, word in enumerate((pair + (0, 2), (0, 2) + pair)):
                    active.append(_active(w, labs[4], labels, seed, word, side))
    raw = json.dumps(
        {"worlds": structures, "cases": rows, "active": active},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    report = {
        "sha256": sha256(raw).hexdigest(),
        "seeds": SEEDS,
        "active_seeds": ACTIVE_SEEDS,
        "world_profiles": Counter(
            json.dumps({k: v for k, v in s.items() if k != "labels"}, sort_keys=True)
            for s in structures.values()
        ),
        "recovered_all_four": sum(
            set(s["labels"]) == set(range(4)) and len(s["labels"]) == 4
            for s in structures.values()
        ),
        "cases": {k: _summarize(v) for k, v in rows.items()},
        "active": {"tasks": len(active)},
    }
    report["world_profiles"] = [
        {"worlds": count, **json.loads(k)}
        for k, count in report["world_profiles"].items()
    ]
    for m in ("first", "disagreement"):
        out = [r[m] for r in active]
        report["active"][m] = {
            "after_one": sum(len(r["steps"]) == 1 and r["identified"] for r in out),
            "identified": sum(r["identified"] for r in out),
            "rounds": sum(len(r["steps"]) for r in out),
            "round_counts": Counter(str(len(r["steps"])) for r in out),
            "statuses": Counter(r["status"] for r in out),
        }
    return report, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        help="new .json.gz file for every decision and held-out error",
    )
    parser.add_argument(
        "--check", action="store_true", help="compare with the committed run"
    )
    args = parser.parse_args()
    report, raw = evaluate()
    if args.out:
        with args.out.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
    result = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.check:
        if result != EVIDENCE.read_text(encoding="utf-8"):
            raise SystemExit("Results differ from the recorded run")
        print("Exact law replay", report["sha256"])
    else:
        print(result, end="")


if __name__ == "__main__":
    main()

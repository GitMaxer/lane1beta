"""Reproducible, supervised compositional retrieval challenge. All scenes synthetic."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from . import HMCE, Code, Profile

SEEDS = (3013, 3041, 3067)
TYPES = ("core", "hub", "bridge", "path", "cluster")
PAIRS = tuple(combinations(range(5), 2))
UNSEEN = {(0, 1), (2, 3), (0, 4)}
ARMS = (
    "orientation",
    "A",
    "B1",
    "B2",
    "C",
    "flat",
    "compact",
    "shuffled",
    "given_types",
)


def _labels(pair):
    return {k: int(i in pair) for i, k in enumerate(TYPES)}


def _one(tags):
    return {max(tags, key=tags.get): 1.0} if tags and max(tags.values()) > 0.5 else {}


def _summary(rows):
    report = {}
    for mode in ARMS:

        def count(part, arm=mode):
            return {
                "n": len(part),
                "correct": sum(r[arm] == r["target"] for r in part),
                "ties": sum(r[arm] is None for r in part),
            }

        report[mode] = {
            "all": count(rows),
            "unseen_combinations": count([r for r in rows if r["unseen"]]),
        }
    return report


def _winner(scores):
    ranked = sorted(scores.items(), key=lambda p: -p[1])
    return ranked[0][0] if ranked[0][1] > ranked[1][1] + 1e-10 else None


def run(seed):
    from knowledge_core import Cue, Evidence, KnowledgeCore

    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.normal(size=(64, 64)))[0]
    core = KnowledgeCore(roles=("term", "meaning"))
    mem = HMCE(core)

    def signal(pair, domain):
        return (
            basis[pair[0]]
            + basis[pair[1]]
            + 0.4 * basis[5 + domain]
            + rng.normal(0, 0.27, 64)
        )

    def add(scope, term, pair, domain, o):
        identity = "sense/" + o
        core.add_anchor(identity, signal(pair, domain))
        for w in ("left", "right"):
            core.observe(
                Evidence(
                    scope,
                    o + w,
                    o,
                    w,
                    w,
                    -1,
                    "append",
                    (("term", term), ("meaning", identity)),
                )
            )
        return identity

    # Seven pairs for fit. Other pairs occur only in the candidate bank and test queries.
    core.add_anchor("fit", basis[10])
    fit = []
    for trial in range(8):
        for i, pair in enumerate(PAIRS):
            if pair not in UNSEEN:
                o = f"fit/{trial}/{i}"
                add("train", "fit", pair, trial % 2, o)
                fit.append((o, pair))
    for o, pair in fit:
        mem.annotate("train", o, "meaning", Profile(_labels(pair), confidence=1))
    records = []
    before = {}
    for scene in range(4):
        scope = f"test/{scene}"
        core.add_anchor(scope, basis[scene + 12])
        senses = []
        for i, pair in enumerate(PAIRS):
            for d in (0, 1):
                o = f"{scope}/{i}/{d}"
                identity = add(scope, scope, pair, d, o)
                senses.append((identity, o, pair, d))
                before[identity] = core.anchors.digest(identity)

        bank = {}
        for identity, o, pair, d in senses:
            p = Profile(_labels(pair), domain={str(d)}, confidence=1)
            bank[identity] = mem.annotate(scope, o, "meaning", p).code
        refs = tuple((scope + w, w) for w in ("w1", "w2"))
        for e, w in refs:
            core.observe_cue(scope, scope, "term", scope, e, w)
        cues = (Cue("term", scope, refs, scope),)
        for target, _, pair, d in senses:
            x = signal(pair, d)
            predicted = dict(mem.classify("train", "meaning", x).categories)
            domain = {"domain": {str(d)}}
            hybrid = Profile(predicted, **domain)
            estimate = Profile(predicted)
            route = mem.query(
                scope, cues, "meaning", x, Profile(**domain), estimate=estimate
            )
            # One simulated truthful answer only after the router has chosen a coordinate.
            after = route
            if route.question:
                label = route.question.removeprefix("category.")
                reply = Profile({label: _labels(pair)[label]}, **domain)
                after = mem.query(scope, cues, "meaning", x, reply, estimate=estimate)
            if route.answer.status != "ambiguous" or route.answer.identity is not None:
                raise RuntimeError("expected ambiguous source")
            scores = {k: {} for k in ARMS}
            queries = {
                "orientation": Profile(),
                "A": Profile(**domain),
                "B1": Profile(_one(predicted)),
                "B2": Profile(predicted),
                "C": hybrid,
                "shuffled": Profile(
                    dict(zip(TYPES, np.roll(list(predicted.values()), 1))), **domain
                ),
                "given_types": Profile(_labels(pair), **domain),
            }
            q = {k: Code(x, p) for k, p in queries.items()}
            compact = q["C"].compact()
            for identity, row in bank.items():
                tags = dict(row.profile.categories)
                for mode, query in q.items():
                    candidate = (
                        Code(row.x, Profile(_one(tags))) if mode == "B1" else row
                    )
                    scores[mode][identity] = query.match(candidate).score
                # Additive comparator uses the same signed labels and domain but no product.
                match = q["C"].match(row)
                linear = sum(
                    (2 * v - 1) * (2 * tags[k] - 1) for k, v in predicted.items()
                )
                denom = sum(abs(2 * v - 1) for v in predicted.values())
                scores["flat"][identity] = (
                    match.angle + match.state + linear / max(1.0, denom)
                )
                scores["compact"][identity] = float(compact @ row.compact())
            winners = {k: _winner(v) for k, v in scores.items()}
            if route.candidates[0].identity != winners["C"]:
                raise RuntimeError("adapter/ranking mismatch")
            records.append(
                dict(
                    target=target,
                    unseen=pair in UNSEEN,
                    hypothesis=route.hypothesis,
                    question=route.question,
                    after=after.hypothesis,
                    **winners,
                )
            )
    drift = sum(core.anchors.digest(i) != h for i, h in before.items())
    return {
        "seed": seed,
        "fit": len(fit),
        "checked_anchors": len(before),
        "drift": drift,
        "rows": records,
    }


def evaluate():
    from ..global_merge.smoke import SHARED

    sys.path.extend(map(str, SHARED))
    runs = [run(s) for s in SEEDS]
    rows = [r for result in runs for r in result["rows"]]
    return {
        "scope": "synthetic",
        "per_seed": runs,
        "summary": _summary(rows),
        "routing": {
            "n": len(rows),
            "questions": sum(r["question"] is not None for r in rows),
            "after_hypotheses": sum(r["after"] is not None for r in rows),
            "after_correct": sum(r["after"] == r["target"] for r in rows),
            "hypotheses": sum(r["hypothesis"] is not None for r in rows),
            "correct": sum(r["hypothesis"] == r["target"] for r in rows),
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = evaluate()
    with args.out.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    for mode, metrics in result["summary"].items():
        print(mode, metrics)
    print(result["routing"])

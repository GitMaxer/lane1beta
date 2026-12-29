"""Independently replay sweep decisions and vary only the writing threshold."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes.audit_dependence import REPORT, graph, prev, prior, require

ODDS = (Fraction(101, 100), 2, 4, 8, 16, 32, 64, 128)
BINOMIAL = [comb(12, d) for d in range(13)]


def inventory(folder, seed):
    """Derive 12-bit answers in canonical world order using the old text-only solver."""
    trial = json.loads((folder/"learning.jsonl").read_bytes().splitlines()[0])
    _, units, pairs = next(prev.data.corpus(seed))
    vocab = prev.vocabulary(seed)
    rows = prev.observations(trial, units, vocab, None)
    views = []
    observed = []

    def collect(masks, keys, terms, by_head):
        options = prior.prior.partitions(rows, masks, terms, by_head, True)
        ordered = sorted(masks, key=lambda m: tuple((m >> k) & 1 for k in range(len(keys))))
        for m in ordered:
            views.append(sum((m in opt[3]) << i for i, opt in enumerate(options)))
        for _, left, right, _ in options:
            observed.append(rows[pairs[left]]["ids"][-1] == rows[right]["ids"][-1])
        return masks

    prev.solve(rows, vocab, collect)
    require(len(set(views)) == len(views) == 924 and len(observed) == 12, "Invalid views")
    return views, sum(answer << i for i, answer in enumerate(observed))


def challenge(views, reports, truth, seed):
    """All three sources answer every question in these stress tests."""
    votes = {s: [bool(bits & (1 << k)) for k in range(12)] for s, bits in reports.items()}
    checked = {}
    live = views
    for step in range(3):
        priorities = {}
        for k in range(12):
            n = sum(bool(w & (1 << k)) for w in live)
            if 0 < n < len(live):
                disagree = len({v[k] for v in votes.values()}) > 1
                priorities[k] = (disagree == (step < 2), min(n, len(live)-n))
        best = max(priorities.values())
        tied = [k for k in priorities if priorities[k] == best]
        idx = random.Random(seed+step).choice(tied)
        checked[idx] = bool(truth & (1 << idx))
        live = [w for w in live if bool(w & (1 << idx)) == checked[idx]]
    edges, groups = graph(votes, checked)
    return list(checked), live, [e["left"]+e["right"] for e in edges if e["linked"]], groups


def decisions(live, reports, truth, groups):
    # Multiplying within each component then taking its geometric mean.
    # Three respondents permit only one non-singleton component.
    power = max(map(len, groups))
    scores = []
    for world in live:
        loss = 1
        for group in groups:
            for name in group:
                errors = (world ^ reports[name]).bit_count()
                loss *= BINOMIAL[errors] ** (power // len(group))
        scores.append((loss, world))
    scores.sort()
    minimum, leader = scores[0]
    support = any((leader ^ x) in (0, 4095) for x in reports.values())
    for cut in ODDS:
        enough = support and scores[1][0] >= minimum * cut**power
        yield cut, ("right" if leader == truth else "wrong") if enough else "defer"


def evaluate(folder, seed):
    views, target = inventory(folder, seed)
    totals = defaultdict(Counter)
    samples = json.loads((folder/"sweep.json").read_bytes())
    require(samples["seed"] == seed and views[samples["truth"]] == target, "Wrong target")
    for filename in ("worlds.csv", "noise.csv"):
        data = (folder/filename).read_bytes()
        require(sha256(data).hexdigest() == samples["files"][filename], "Sweep digest")
        for r in csv.DictReader(data.decode().splitlines()):
            world = views[int(r["world"])]
            if filename == "worlds.csv":
                condition = r["coalition"]
                truth = target
                reports = dict(a=world, b=world, c=truth if condition == "pair" else world)
                require((truth ^ world).bit_count() == int(r["distance"]), "Wrong distance")
            else:
                condition = r["condition"]
                truth = world
                rng = random.Random(10000*seed+int(r["draw"]))
                require(views[rng.randrange(len(views))] == truth, "Noise draw")
                a, b = [truth ^ sum((rng.random() < .25) << k for k in range(12)) for _ in range(2)]
                reports = dict(a=a, b=a if condition == "copied" else b, c=truth)
                require(all(int(r[key][::-1], 2) == bits for key, bits in
                            [("a", a), ("b", reports["b"]), ("truth", truth)]), "Wrong noise")
            checked, live, links, groups = challenge(views, reports, truth, seed)
            require(checked == [int(r[f"check{k}"]) for k in range(1, 4)] and
                    len(live) == int(r["remaining"]) and "|".join(links) == r["links"], "Check drift")
            for arm, components in (("I", [[s] for s in reports]), ("B", groups)):
                for threshold, result in decisions(live, reports, truth, components):
                    if threshold == 4:
                        require(result == r[arm], "Wrong recorded result")
                    totals[condition, threshold, arm][result] += 1
    rows = [[mode, float(cut), arm, counts["right"], counts["wrong"], counts["defer"]]
            for (mode, cut, arm), counts in sorted(totals.items())]
    return prev.ep.table("mode threshold arm right wrong defer", rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("directories", type=Path, nargs="*")
    args = parser.parse_args()
    for folder in args.directories or [REPORT/f"seed{s}" for s in (71, 83)]:
        seed = json.loads((folder/"sweep.json").read_bytes())["seed"]
        table = evaluate(folder, seed)
        dest = folder/"thresholds.csv"
        if args.write:
            with dest.open("x", encoding="utf-8", newline="") as out:
                out.write(table)
        else:
            require(dest.read_bytes() == table.encode(), "Threshold drift")
        print(seed, sha256(table.encode()).hexdigest())

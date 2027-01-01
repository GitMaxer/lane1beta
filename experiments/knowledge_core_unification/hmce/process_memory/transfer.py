"""Final unseen-world comparison: no indicator of a changed law goes to the policy."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..active_causality.world import NATIVE
from .experiment import START, add, challenge, pack, score_predictions, structure
from .memory import Journal, Unresolved
from .sandbox import AUDIT, TEST, TRAIN, World
from .selection import design


def compare(w, history, n, source, *, test_aliases=False):
    row = Counter(worlds=1, train=n, test=TEST)
    for key, origin in (("cold_", None), ("auto_", source)):
        try:
            log = Journal.learn(history[-n:], len(w.wiring))
            review = design(log, source=origin, budget=AUDIT, test_aliases=test_aliases)
            row[key + "proposed_" + review.mode] += 1
            row[key + "distinct"] += review.distinctions
            if test_aliases:
                row[key + "invariants"] += review.invariants
            branches = w.fork(review.words)
            row[key + "pairs"] += sum(map(len, branches))
            row[key + "copies"] += len(branches)
            row[key + "missing"] += sum(
                e.after is None for branch in branches for e in branch
            )
            memory = review.verify(branches).advance(w.commands[TRAIN:START])
        except Unresolved as exc:
            row[key + str(exc)] += 1
            row[key + "skip"] += TEST
            continue
        row[key + "accepted"] += 1
        row[key + "selected_" + review.mode] += 1
        row[key + "imported"] += sum(p.imported for p in memory.network.processes)
        report = challenge(w, memory)
        for k in ("tp", "fp", "exact_links", "witnessed", "probe_commands"):
            row[key + k] += report[k]
        totals = score_predictions(w, memory)
        add(row, key, totals)
        row[key + "unsafe"] += int(totals["errors"] > 0)
    return row


def run():
    data = defaultdict(dict)
    for seed in range(8601, 8613):
        charge, source = structure(World(seed, "chain"))
        data["source"][str(seed)] = charge
        for scenario in ("target", "foreign"):
            world = World(seed, scenario)
            history, _ = world.observations()
            for n in (96, 160, 256):
                data[f"{scenario}_{n}"][str(seed)] = compare(world, history, n, source)
    return {k: pack(rows) for k, rows in data.items()}


def cross(folder):
    data = defaultdict(dict)
    for src, dst in zip(NATIVE, reversed(NATIVE), strict=True):
        charge, source = structure(World(src, "chain", "events", folder))
        key = f"{src}-{dst}"
        data["source"][key] = charge
        for scenario in ("target", "foreign"):
            world = World(dst, scenario, "events", folder)
            history, _ = world.observations()
            data[scenario][key] = compare(world, history, 256, source)
    return {k: pack(rows) for k, rows in data.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--native",
        type=Path,
        help="run only the separate cross-initialization comparison",
    )
    args = parser.parse_args()
    data = cross(args.native) if args.native else run()
    filename = "cross.json" if args.native else "transfer.json"
    if args.check:
        expected = json.loads(Path(__file__).with_name(filename).read_text())
        if data != expected:
            raise SystemExit("different transfer results")
        print("Exact replay:", ", ".join(data))
    else:
        print(json.dumps(data, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

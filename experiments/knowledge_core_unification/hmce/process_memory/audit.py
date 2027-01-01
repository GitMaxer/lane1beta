"""Equal-cost re-evaluation after the first transfer study, including fresh worlds."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .experiment import HELD, START, add, pack, score_predictions, structure
from .intervention import schedule
from .memory import Journal, Unresolved, propose
from .sandbox import AUDIT, TEST, TRAIN, World

FRESH = range(8401, 8413)


def compare(w, history, review, n, source, mode):
    row = Counter(worlds=1, test=TEST, train=n)
    try:
        log = Journal.learn(history[-n:], len(w.wiring))
        if mode != "cold" and source is None:
            raise Unresolved("no_source")
        proposal = propose(
            log, source=source if mode != "cold" else None, fallback=mode == "mixed"
        )
    except Unresolved as exc:
        row["train_" + str(exc)] += 1
        for arm in ("random", "active"):
            row[arm + "_skip"] += TEST
        return row
    row["proposed"] += 1
    for arm in ("random", "active"):
        key = arm + "_"
        try:
            branches = (
                [review] if arm == "random" else w.fork(schedule(proposal, AUDIT))
            )
            row[key + "pairs"] += sum(map(len, branches))
            row[key + "copies"] += len(branches)
            row[key + "missing"] += sum(
                e.after is None for branch in branches for e in branch
            )
            # Review starts on fork(s) from the last training position. The
            # main world advances through the same command IDs in both arms.
            anchor = proposal.review(branches)
            memory = anchor.advance(w.commands[TRAIN:START])
        except Unresolved as exc:
            row[key + str(exc)] += 1
            row[key + "skip"] += TEST
            continue
        row[key + "accepted"] += 1
        row[key + "imported"] += sum(int(p.imported) for p in memory.network.processes)
        totals = score_predictions(w, memory)
        row[key + "unsafe"] += int(totals["errors"] > 0)
        add(row, key, totals)
    return row


def run(seeds):
    groups = defaultdict(dict)
    for seed in seeds:
        _, source = structure(World(seed, "chain"))
        for scenario in ("wide", "target", "foreign"):
            w = World(seed, scenario)
            history, review = w.observations()
            modes = ("cold",) if scenario == "wide" else ("cold", "aligned", "mixed")
            for mode in modes:
                for n in (TRAIN,) if scenario == "wide" else (96, 160, 256):
                    row = compare(w, history, review, n, source, mode)
                    groups[f"{scenario}_{mode}_{n}"][str(seed)] = row
    return {k: pack(v) for k, v in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = {"held": run(HELD), "fresh": run(FRESH)}
    if args.check:
        expected = json.loads(Path(__file__).with_name("audit.json").read_text())
        if data != expected:
            raise SystemExit("different intervention review")
        print("Exact replay:", ", ".join(data))
    else:
        print(json.dumps(data, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

"""Test whether learning the neighborhood can recover displaced joint signals."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .topology import fit_neighbors
from .zone_probe import _panel
from .zones import NEXT, ZoneBank, Zones

SEEDS = (9203, 9221, 9239, 9257, 9277, 9293)
EVIDENCE = Path(__file__).with_name("evidence") / "topology.json"


def _order(key, seed):
    slots = np.arange(64).reshape(8, 8)
    if key == "random":
        rng = np.random.default_rng((seed, 2026))
        return np.stack([rng.permutation(row) for row in slots]).ravel()
    if key == "interleaved":
        return slots[:, [0, 2, 4, 6, 1, 3, 5, 7]].ravel()
    if key == "across":
        return slots.reshape(4, 16)[:, [*range(0, 16, 2), *range(1, 16, 2)]].ravel()
    if key != "original":
        raise ValueError(key)
    return slots.ravel()


def _raw(seed, key):
    order = _order(key, seed)

    def observe(x, m):
        return x[:, order], m[:, order]

    train, held = _panel(seed, "mixed", observe=observe)
    return train, tuple(
        (name, window, cue[order], partial) for name, window, cue, partial in held
    )


def _bank(train, neighbors):
    return ZoneBank(
        tuple((n, g, Zones.observe(*w, neighbors=neighbors)) for n, g, w in train),
        "covariant",
    )


def evaluate():
    scores = defaultdict(Counter)
    layouts = defaultdict(list)
    for seed in SEEDS:
        for key in ("original", "random", "interleaved", "across"):
            train, held = _raw(seed, key)
            perm = np.random.default_rng((seed, 2027)).permutation(len(train))
            shuffled = tuple(
                (train[j][0], g, w) for j, (_, g, w) in zip(perm, train, strict=True)
            )
            for mode, neighbors in (
                ("fixed", NEXT),
                ("learned", fit_neighbors(train)),
                ("control", fit_neighbors(shuffled)),
            ):
                bank = _bank(train, neighbors)
                category = key + "/" + mode
                permuted = _order(key, seed)
                partner = permuted ^ 1
                informative = permuted >= 48
                links = (permuted[neighbors] == partner) & informative
                layouts[category].append(
                    {
                        "seed": seed,
                        "linked": int(links.sum()),
                        "stored": int((bank.pair_slots & links).sum()),
                        "width": bank.width,
                        **bank.storage,
                    }
                )
                queries = tuple(bank.observe(*w) for _, w, _, _ in held)
                cues = np.stack([x[2] for x in held])
                for (target, _, _, partial), nav in zip(
                    held, bank.read_many(queries, cues), strict=True
                ):
                    result = scores[category + ("/half" if partial else "/full")]
                    result[
                        "correct"
                        if nav.winner == target
                        else "abstain"
                        if nav.winner is None
                        else "wrong"
                    ] += 1
    return {"seeds": list(SEEDS), "accuracy": dict(scores), "layouts": dict(layouts)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = evaluate()
    if args.check:
        if report != json.loads(EVIDENCE.read_text(encoding="utf-8")):
            raise SystemExit("Topology replay differs")
        print("Exact topology replay")
    else:
        print(json.dumps(report, indent=2, sort_keys=True))

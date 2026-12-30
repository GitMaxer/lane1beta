"""Held-out microzone panels, a shared 64D input and paired contextual exceptions."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from . import EvolvingGraph
from .context_probe import _trial
from .law_probe import AB, _world
from .router import specialize
from .zones import MODES, ZoneBank, Zones

SEEDS = (8501, 8513, 8521, 8537, 8543, 8563)
CASES = ("neutral", "middle", "fine", "pair", "precision", "mixed")
EVIDENCE = Path(__file__).with_name("evidence") / "zones.json"


def _sample(rng, signs, case, keep=1.0, amplitude=None, *, observe=Zones.observe):
    """Eight time samples. Walsh pairs have equal marginal counts."""
    t = np.arange(8)[:, None]
    phase = rng.choice([-1, 1], (1, 64))
    pulse = (1 - 2 * (t % 2)) * phase
    pair = (
        np.where(np.arange(32) % 2 == 0, 1 - 2 * (t % 2), 1 - 2 * ((t // 2) % 2))
        * phase[:, ::2]
    )
    sync = np.empty((8, 64))
    sync[:, ::2] = pair
    sync[:, 1::2] = pair * signs[1::2]
    choices = {
        "neutral": pulse * (signs > 0),
        "middle": phase * 0.5 * (1 + pulse * (signs > 0)),
        "fine": phase * 0.25 * (1 + pulse * (signs > 0)),
        "pair": sync,
        "precision": np.broadcast_to(0.38 + 0.02 * signs, (8, 64)),
    }
    # Keep the direction of the scalar features across windows. Randomize timing only.
    for key in ("middle", "fine"):
        choices[key] = np.abs(choices[key])
    if case == "mixed":
        x = np.hstack(
            [choices[k][:, 16 * i : 16 * (i + 1)] for i, k in enumerate(CASES[:4])]
        )
    else:
        x = choices[case]
    # Group-level perturbation changes strength without encoding class in the noise.
    x = x * rng.uniform(0.98, 1, (1, 64))
    if amplitude is not None:
        x = np.clip(amplitude * x + rng.normal(0, 0.04, x.shape), -1, 1)
    mask = np.broadcast_to(rng.random((1, 64)) < keep, x.shape)
    return observe(np.where(mask, x, 0.0), mask)


def _panel(seed, case, *, observe=Zones.observe):
    rng = np.random.default_rng((seed, CASES.index(case)))
    patterns = (1 - 2 * ((np.arange(16)[:, None] >> np.arange(4)) % 2))[
        rng.permutation(16)
    ]
    signs = np.repeat(patterns, 16, axis=1)
    train = tuple(
        (str(i), f"g{i}-{j}", _sample(rng, s, case, observe=observe))
        for i, s in enumerate(signs)
        for j in range(4)
    )
    held = tuple(
        (
            str(i),
            _sample(rng, s, case, 0.5 if j >= 4 else 1.0, observe=observe),
            rng.uniform(-1.0, 1.0, 64),
            j >= 4,
        )
        for i, s in enumerate(signs)
        for j in range(8)
    )
    return train, held


def _law_panel(seed, w, lab, *, case="pair", position=0):
    """Same initial distribution across contexts. Only the typed observations distinguish them."""
    rng = np.random.default_rng((seed, 937))
    fields = {}

    def rows(prefix, n, active, paired=False):
        word = list(AB)
        if active:
            word[position] = 4
        rows = []
        for i in range(n):
            key = f"{prefix}-{i}"
            z = rng.normal(size=6)
            # The input observation is created before executing the environment.
            fields[key] = _sample(rng, np.full(64, 1 if active else -1), case)
            rows.append(_trial(w, z, word, key, paired, False, rng))
        return tuple(rows)

    def mix(left, right):
        joined = left + right
        result = []
        for i, j in enumerate(rng.permutation(len(joined))):
            t = joined[j]
            key = f"mix-{len(fields)}-{i}-{t.group[0]}"
            fields[key] = fields.pop(t.group)
            result.append(type(t)(key, t.before, t.after, t.branches))
        return tuple(result)

    prior = lab.verify(rows("a", 24, False), rows("b", 16, False, True)).contexts()
    facts = mix(rows("f0", 16, False), rows("f1", 24, True))
    probes = mix(rows("p0", 12, False, True), rows("p1", 16, True, True))
    mapping = fields.copy()
    held = rows("old", 24, False) + rows("novel", 24, True)
    return prior, facts, probes, mapping, tuple((t, fields[t.group]) for t in held)


def _laws(seed):
    w = _world(seed)
    lab = EvolvingGraph(*w.batches).law_space(2)
    prior, f, p, fields, held = _law_panel(seed, w, lab, position=SEEDS.index(seed) % 2)
    raw = prior.evolve(f, p)
    results = {"64D": (raw.status, [raw.predict(t.before) for t, _ in held])}
    for mode in (
        "triangle",
        "five",
        "nine",
        "regional",
        "adaptive",
        "compact",
        "scaled",
        "projected",
        "covariant",
    ):
        revision = specialize(prior, f, p, fields, mode=mode)
        results[mode] = (
            revision.status,
            [revision.predict(t.before, v) for t, v in held],
        )
        if mode == "adaptive":
            results["swapped"] = (
                revision.status,
                [
                    revision.predict(t.before, held[(i + 24) % 48][1])
                    for i, (t, _) in enumerate(held)
                ],
            )
    return {
        k: (
            status,
            [
                (
                    r.status,
                    round(
                        float(
                            np.sum(
                                (
                                    (r.vector if r.vector is not None else t.before)
                                    - t.after
                                )
                                ** 2
                            )
                        ),
                        10,
                    ),
                )
                for r, (t, _) in zip(predictions, held, strict=True)
            ],
        )
        for k, (status, predictions) in results.items()
    }


def _stress(seeds=(8609, 8623, 8641, 8663, 8681, 8693), amplitudes=(0.5, 0.7, 0.9)):
    out = defaultdict(Counter)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        signs = np.repeat(
            1 - 2 * ((np.arange(16)[:, None] >> np.arange(4)) % 2), 16, axis=1
        )
        for amp in amplitudes:

            def window(s, amp=amp, rng=rng):
                return _sample(rng, s, "pair", amplitude=amp)

            train = tuple(
                (str(i), f"b{i}-{j}", window(s))
                for i, s in enumerate(signs)
                for j in range(4)
            )
            held = tuple(
                (str(i), window(s)) for i, s in enumerate(signs) for _ in range(4)
            )
            for mode in (
                "five",
                "regional",
                "adaptive",
                "compact",
                "scaled",
                "projected",
                "covariant",
            ):
                bank = ZoneBank(train, mode)
                counts = out[f"{amp}/{mode}"]
                targets, queries = zip(*held, strict=True)
                readings = bank.read_many(queries, np.zeros((len(queries), 64)))
                for label, nav in zip(targets, readings, strict=True):
                    counts[
                        "correct"
                        if nav.winner == label
                        else ("abstain" if nav.winner is None else "wrong")
                    ] += 1
    return dict(out)


def _transfer_window(rng, signs, coordinate, amplitude, noise):
    """The informative component at either endpoint is polarity or magnitude.
    Orthogonal carriers randomize sign while preserving magnitude correlation.
    """
    t = np.arange(8)[:, None]
    left = (1 - 2 * (t % 2)) * rng.choice([-1, 1], (1, 32))
    right = left * signs[1::2]
    values = np.empty((8, 64))
    for side, (wave, magnitude) in enumerate(
        ((left, coordinate // 2), (right, coordinate % 2))
    ):
        if magnitude:
            carrier = 1 - 2 * ((t >> (side + 1)) % 2)
            wave = carrier * (1 + wave) / 2
        values[:, side::2] = wave
    values = amplitude * values + rng.normal(0, noise, values.shape)
    return Zones.observe(np.clip(values, -1, 1), np.ones(values.shape, bool))


def _transfer(seeds, fit_amplitude, test_amplitude, noise):
    results = defaultdict(Counter)
    signs = np.repeat(
        1 - 2 * ((np.arange(16)[:, None] >> np.arange(4)) % 2), 16, axis=1
    )
    for seed in seeds:
        for coordinate in range(4):
            rng = np.random.default_rng((seed, coordinate))
            train = tuple(
                (
                    str(i),
                    f"w{i}-{j}",
                    _transfer_window(rng, s, coordinate, fit_amplitude, noise),
                )
                for i, s in enumerate(signs)
                for j in range(4)
            )
            held = tuple(
                _transfer_window(rng, s, coordinate, test_amplitude, noise)
                for s in signs
                for _ in range(4)
            )
            for mode in (
                "nine",
                "regional",
                "adaptive",
                "scaled",
                "projected",
                "covariant",
            ):
                bank = ZoneBank(train, mode)
                scores = results[f"{coordinate}/{mode}"]
                for i, nav in enumerate(
                    bank.read_many(held, np.zeros((len(held), 64)))
                ):
                    scores[
                        "correct"
                        if nav.winner == str(i // 4)
                        else ("abstain" if nav.winner is None else "wrong")
                    ] += 1
    return dict(results)


def evaluate():
    rows = defaultdict(list)
    sizes = defaultdict(list)
    laws = defaultdict(list)
    for seed in SEEDS:
        for case in CASES:
            train, held = _panel(seed, case)
            for mode in MODES:
                bank = ZoneBank(train, mode)
                sizes[mode].append((bank.width, bank.storage))
                readings = bank.read_many(
                    tuple(x[1] for x in held), np.stack([x[2] for x in held])
                )
                for (label, _, _, partial), nav in zip(held, readings, strict=True):
                    rows[case, mode, partial].append(
                        (seed, label, nav.status, nav.winner)
                    )
        for mode, score in _laws(seed).items():
            laws[mode].append(score)
    raw = json.dumps(
        {"panels": list(rows.values()), "sizes": sizes, "laws": laws},
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    report = {
        "sha256": sha256(raw).hexdigest(),
        "seeds": list(SEEDS),
        "accuracy": {},
        "storage": {},
        "laws": {},
        "transfer": _transfer((9001, 9011, 9029, 9041, 9067, 9091), 0.5, 0.35, 0.03),
        "shift": {
            str(a): _transfer((9103, 9127, 9133, 9151, 9173, 9187), 0.6, a, 0.05)
            for a in (0.3, 0.85)
        },
    }
    for (case, mode, partial), data in rows.items():
        key = case + ("/half" if partial else "/full")
        report["accuracy"].setdefault(key, {})[mode] = [
            sum(t[1] == t[3] for t in data),
            sum(t[3] is None for t in data),
            len(data),
        ]
    for mode, items in sizes.items():
        report["storage"][mode] = {
            "width": Counter(str(t[0]) for t in items),
            "bytes_per_row": sorted({t[1]["payload"] // 16 for t in items}),
            "max_layout_and_tables": max(
                t[1]["layout"] + t[1]["tables"] for t in items
            ),
        }
    for mode, items in laws.items():
        r = {"edits": Counter(t[0] for t in items)}
        for part, segment in (("old", slice(0, 24)), ("new", slice(24, 48))):
            values = [a for _, scores in items for a in scores[segment]]
            issued = [v for s, v in values if s == "forecast"]
            r[part] = {
                "n": len(values),
                "issued": len(issued),
                "mse_issued": round(float(np.mean(issued)), 8) if issued else None,
                "mse_all": round(float(np.mean([v for s, v in values])), 8),
            }
        report["laws"][mode] = r
    report["mixed_layout"] = {
        mode: [list(item) for item in entries[len(CASES) - 1 :: len(CASES)]]
        for mode, entries in sizes.items()
    }
    report["stress"] = _stress()
    report["fresh"] = _stress(
        (8903, 8923, 8941, 8951, 8971, 8999), (0.35, 0.55, 0.75, 0.95)
    )
    return report


def timing():
    """Warm CPU reads, excluding training, on one shared mixed panel."""
    train, held = _panel(SEEDS[0], "mixed")
    result = {}
    queries = tuple(q for _, q, _, _ in held)
    cues = np.stack([cue for _, _, cue, _ in held])
    for mode in MODES:
        bank = ZoneBank(train, mode)
        times = {"single": [], "batch": []}
        for _ in range(9):
            start = perf_counter_ns()
            single = tuple(
                bank.read(q, cue) for q, cue in zip(queries, cues, strict=True)
            )
            mid = perf_counter_ns()
            batch = bank.read_many(queries, cues)
            end = perf_counter_ns()
            if any(
                a.ranking != b.ranking or a.status != b.status
                for a, b in zip(single, batch, strict=True)
            ):
                raise AssertionError("batch changed ranking")
            times["single"].append((mid - start) / len(held) / 1000)
            times["batch"].append((end - mid) / len(held) / 1000)
        result[mode] = {
            k: [round(float(v), 2) for v in np.quantile(t[1:], [0.25, 0.5, 0.75])]
            for k, t in times.items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = timing() if args.timing else evaluate()
    if args.check:
        if report != json.loads(EVIDENCE.read_text(encoding="utf-8")):
            raise SystemExit("Microzone replay differs")
        print("Exact microzone replay", report["sha256"])
    else:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))

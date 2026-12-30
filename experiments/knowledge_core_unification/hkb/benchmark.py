"""CPU-only prospective HKB panels. Run from repository root with one BLAS thread."""

from __future__ import annotations

import hashlib
import itertools
import json
import platform
import sys
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np

from .body import KnowledgeBody
from .contract import LABELS, encode
from .example import FIXTURE, demo, duplicate, new_body, packet, vertex, witness
from .geometry import FORMATS, pack, project, reconstruct

SEEDS = (6121, 6131, 6143)
CODECS = (*FORMATS, "adaptive")


def clean(f):
    return replace(f, route="", inspected=0)


def score(p, expected):
    if p is None:
        return "missing"
    ordered = np.sort(p)
    if ordered[-1] - ordered[-2] <= 1e-5:
        return "tie"
    return "correct" if int(np.argmax(p)) == expected else "wrong"


def panels(seed, noisy):
    """Same marginals within each facet. Different ordered transition tables."""
    rng = np.random.default_rng(seed)
    perms = list(itertools.permutations(range(3)))

    turns = [p for p in perms if (p[1] - p[0]) % 3 == 1]
    swaps = [p for p in perms if p not in turns]
    truth = np.array(
        [group[rng.integers(3)] for group in (turns, swaps) for _ in range(32)]
    )
    rng.shuffle(truth, axis=0)
    # Each approved event is attested twice. The second group sees the same
    # observation, including its corruption. Copies are not independent trials.
    rows = []
    observed = np.zeros((64, 3, 3), dtype=np.float64)
    for rep in range(8):
        out = truth.copy()
        if noisy and rep % 2:
            for i in range(len(out)):
                rng.shuffle(out[i])
        for x in range(3):
            observed[np.arange(64), x, out[:, x]] += 1
            rows.append(
                (
                    {k: vertex(x) for k in LABELS},
                    {k: vertex(y) for k, y in zip(LABELS, out[:, x], strict=True)},
                )
            )
    return truth, rows, observed / 24.0


def transfer(seed, noisy, codec):
    truth, events, exact = panels(seed, noisy)
    b = new_body(codec=codec)
    for i, (x, y) in enumerate(events):
        duplicate(b, "train-" + str(i), before=x, after=y)
    counts, bad = {}, {}
    for reverse in (False, True):
        tally = {"correct": 0, "wrong": 0, "tie": 0, "missing": 0}
        mistakes = []
        target = np.argsort(truth, axis=1) if reverse else truth
        for state in range(3):
            q = packet(
                "held", reverse=reverse, micro={k: vertex(state) for k in LABELS}
            )
            assert b.read(q).status == "unknown"
            pred = b.predict(q)
            got = {k: p for k, p, n in pred.features if n == 2}
            for i, label in enumerate(LABELS):
                value = score(got.get(label), target[i, state])
                tally[value] += 1
                if value != "correct":
                    mistakes.append([state, i, value])
        direction = "reverse" if reverse else "forward"
        counts[direction] = tally
        bad[direction] = hashlib.sha256(encode(mistakes)).hexdigest()
    chart, _ = next(iter(b._cache.values()))
    err = max(np.abs(chart.row(i)[2] - exact[i]).max() for i in range(64))
    return {
        "seed": seed,
        "noisy": noisy,
        "codec": codec,
        "width": chart.width,
        "wide_facets": chart.wide.bit_count() if codec == "adaptive" else None,
        "payload": len(chart.payload),
        "max_error": float(err),
        "results": counts,
        "non_success_sha": bad,
    }


def numerical_control():
    rng = np.random.default_rng(SEEDS[0])
    rows = rng.dirichlet(np.ones(9), size=4096).reshape(4096, 3, 3)
    worst = max(
        float(np.max(np.abs(reconstruct(project(j, "joint512"), "joint512") - j)))
        for j in rows
    )
    # Quantize after encoding, not before.
    result = {}
    for codec in CODECS:
        errors = []
        for j in rows[:512]:
            r = pack({0: (2, j)}, codec).row(0)[2]
            errors.append(float(np.max(np.abs(r - j))))
        result[codec] = {
            "n": len(errors),
            "max": max(errors),
            "median": float(np.median(errors)),
        }
    return {"fp64_n": len(rows), "fp64_max": worst, "stored": result}


def _size(x, seen):
    """Approximate reachable Python bytes. Visit shared objects only once."""
    if id(x) in seen:
        return 0
    seen.add(id(x))
    size = sys.getsizeof(x)
    if isinstance(x, Mapping):
        size += sum(_size(k, seen) + _size(v, seen) for k, v in x.items())
    elif isinstance(x, (tuple, list, set, frozenset)):
        size += sum(_size(v, seen) for v in x)
    elif hasattr(x, "__dict__") and not isinstance(x, type):
        size += _size(vars(x), seen)
    return size


def clock(call, values):
    timings, results = [], []
    for value in values:
        start = time.perf_counter_ns()
        results.append(call(value))
        timings.append((time.perf_counter_ns() - start) / 1000.0)
    return (
        {
            "n": len(values),
            "median_us": round(float(np.median(timings)), 2),
            "p95_us": round(float(np.percentile(timings, 95)), 2),
        },
        results,
    )


def scale(n):
    rng = np.random.default_rng(SEEDS[-1] + n)
    entities = [f"i{i}" for i in range(n)]
    b = KnowledgeBody(
        "benchmark", entities, {"give": ("agent", "patient")}, codec="adaptive"
    )

    def record(i, g, revision=0):
        return witness(
            f"s{i}-{g}",
            str(g),
            event=f"e{i}",
            left=entities[i],
            right=entities[(i + 1) % n],
            context=f"c{i % 16}",
            revision=revision,
            before={"agent": vertex(i % 3)},
            after={"agent": vertex((i + 1 + revision) % 3)},
        )

    times = {}
    times["insert"], _ = clock(
        b.write, [record(i, g) for i in range(n) for g in (0, 1)]
    )
    sample = list(map(int, rng.integers(0, n, 64)))
    qs = [packet(entities[i], context=f"c{i % 16}") for i in sample]
    qs += [
        packet(entities[(i + 1) % n], context=f"c{i % 16}", reverse=True)
        for i in sample
    ]
    qs += [packet(entities[i], context="missing") for i in sample[:16]]
    # Warm interpreter paths, not a result memo.
    b.read(qs[0])
    b.read(qs[0], exhaustive=True)
    times["indexed"], indexed = clock(b.read, qs)
    times["scan"], scan = clock(lambda q: b.read(q, exhaustive=True), qs)
    equal = sum(clean(i) == clean(s) for i, s in zip(indexed, scan, strict=True))
    expected = (
        [entities[(i + 1) % n] for i in sample]
        + [entities[i] for i in sample]
        + [None] * 16
    )
    correct = sum(
        f.identity == target and f.status == ("observed" if target else "unknown")
        for f, target in zip(indexed, expected, strict=True)
    )
    assert correct == equal == len(qs)
    active = [packet(entities[i], context=f"c{i}") for i in range(16)]
    times["cold_predict"], cold = clock(b.predict, active)
    times["cached_predict"], warm = clock(b.predict, active * 4)
    assert all(p.route == "fast" for p in warm)
    counts = b.allocation()
    seen = set()
    parts = {
        "atlas_indexes": _size(b._atlas._index, seen),
        "hkb_indexes": _size((b._postings, b._members, b._counts), seen),
        "cache": _size(b._cache, seen),
        "rest": _size(b, seen),
    }
    reported = sum(parts.values())
    journal = b.dumps()

    def write(v):
        return b.write(v, expected_prior=0)

    times["revise"], changed = clock(write, [record(i, 0, 1) for i in range(16)])
    times["revoke"], _ = clock(b.revoke, [x.receipt for x in changed])
    insufficient = sum(b.read(q).status == "insufficient_evidence" for q in active)
    assert insufficient == 16
    return {
        "links": n,
        "sources": 2 * n,
        "timing": times,
        "matched": equal,
        "expected": correct,
        "queries": len(qs),
        "coverage": sum(f.status == "observed" for f in indexed),
        "insufficient": insufficient,
        "ledger": counts,
        "reachable_python_bytes": reported,
        "breakdown": parts,
        "journal_sha": hashlib.sha256(journal).hexdigest(),
        "cold_predicted": sum(bool(p.features) for p in cold),
    }


def retention():
    b = new_body(codec="adaptive")
    duplicate(b)
    held = packet("held")
    a = b.read(FIXTURE)
    p = b.predict(held)
    for i in range(32):
        duplicate(
            b,
            "b" + str(i),
            context=f"second-{i}",
            right="eva",
            after={"agent": vertex(1)},
        )
    old_ok = b.current(FIXTURE, a) and b.prediction_current(held, p)
    new = [packet(context=f"second-{i}") for i in range(32)]
    paired = sum(
        b.read(q).identity == "eva" and np.argmax(b.predict(q).features[0][1]) == 1
        for q in new
    )
    restored = KnowledgeBody.loads(b.dumps())
    assert old_ok and paired == 32 and restored.current(FIXTURE, a)
    return {
        "old_retained": bool(old_ok),
        "new_correct": int(paired),
        "new_n": 32,
        "replay_identical": restored.dumps() == b.dumps(),
        "states": [f["status"] for f in demo()["frames"]],
    }


def main():
    directory = Path(__file__).parent
    files = sorted(directory.glob("*.py")) + [directory / "query.json"]
    timings = [scale(n) for n in (32, 128, 512, 1024)]
    results = [
        transfer(s, noise, c) for s in SEEDS for noise in (False, True) for c in CODECS
    ]
    report = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.machine(),
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "seeds": SEEDS,
        "transfer": results,
        "numerical": numerical_control(),
        "retention": retention(),
        "scaling": timings,
        "native_activation": False,
    }
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

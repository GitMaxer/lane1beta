"""Predeclared HKB-02 panels (#114, comment 8233448385). CPU, no native activation."""
from __future__ import annotations

import json
import platform
from collections import Counter
from itertools import product
from time import perf_counter

import numpy as np

from . import spatial
from .benchmark import _size
from .body import KnowledgeBody
from .contract import LABELS, SPATIAL_EVENT, SPATIAL_QUERY, Observation
from .example import packet, vertex, witness
from .geometry import pack
from .lattice import Field
from .spatial import compile_chart

SEEDS = (814019, 814021, 814027)
CELLS = list(product(range(3), repeat=2))
A, B, T = 11, 47, 15
ZERO = [0.] * 64
LEVELS = {label: 0 for label in LABELS}


def law(x, z, kind):
    if kind == "product":
        return int(x * z % 3)
    return int((x + {"plus": z, "minus": -z, "single": 1, "shuffled": z}[kind]) % 3)


def examples(rng, kind, phases, *, omitted=(2, 2)):
    """No target is injected into X. Even input slot T is independent noise."""
    for phase, count in phases:
        for rep in range(count):
            cells = [c for c in CELLS if phase == "test" or c != omitted]
            y = [law(*c, kind) for c in cells]
            if kind == "shuffled":
                rng.shuffle(y)
            for cell, target in zip(cells, y, strict=True):
                x = rng.integers(3, size=64)
                x[A], x[B] = cell
                yield phase, rep, x, target


def micro(x):
    return {label: vertex(int(k)) for label, k in zip(LABELS, x, strict=True)}


def sample(x):
    return Field(tuple((i, 0, tuple(vertex(int(k)))) for i, k in enumerate(x)))


def tip(scores):
    if scores is None:
        return None
    ranked = [i for i, p in enumerate(scores) if max(scores) - p <= 1e-5]
    return ranked[0] if len(ranked) == 1 else None


def category(guess, target):
    return "abstain" if guess is None else "correct" if guess == target else "wrong"


def read(chart, field):
    pred, _ = chart.predict(field)
    return tip(pred[0].weights) if pred else None


def memory(body):
    seen = set()
    indices = body._postings, body._members, body._counts
    parts = dict(atlas_indexes=_size(body._atlas._index, seen),
                 body_indexes=_size(indices, seen), cache=_size(body._cache, seen),
                 rest=_size(body, seen))
    return dict(parts=parts, bytes=sum(parts.values()))


def panel(seed):
    """Complete wire and Atlas path. Scopes share every fresh input and identity."""
    train = [("fit", 4), ("validate", 3)]
    body = KnowledgeBody("scope-panel", [f"seen{i}" for i in range(56)] +
                         [f"held{i}" for i in range(45)] + ["right"],
                         {"give": ("agent", "patient")})
    data = {}
    for kind in ("plus", "minus", "single", "shuffled", "product"):
        events, table = [], {}
        for k, (phase, rep, x, y) in enumerate(examples(np.random.default_rng(seed), kind, train)):
            rows = []
            for g in (0, 1):
                group = f"{phase}-{rep}-{g}"
                raw = witness(f"{kind}-{k}-{g}", group, event=f"e{k}", scope=kind,
                              version=SPATIAL_EVENT, partition=phase, left=f"seen{k}", right="right",
                              before=micro(x), before_levels=LEVELS, after={LABELS[T]: vertex(y)},
                              after_levels={LABELS[T]: 0})
                body.write(raw)
                rows.append(Observation.parse(raw, {}))
            if phase == "fit":
                table.setdefault((int(x[A]), int(x[B])), np.zeros(3))[y] += 1
            events.append(rows)
        data[kind] = compile_chart(events, 2, pairs=False), table

    counts = Counter()
    fits, cold, warm = {}, [], []
    for kind, (unary, table) in data.items():
        for k, (_, _, x, y) in enumerate(examples(np.random.default_rng(seed+1), kind, [("test", 5)])):
            key = (int(x[A]), int(x[B]))
            condition = "novel" if key == (2, 2) else "known"
            raw = packet(f"held{k}", scope=kind, version=SPATIAL_QUERY, micro=micro(x),
                         levels=LEVELS, cue64=ZERO)
            start = perf_counter()
            r = body.spatial(raw)
            (cold if k == 0 else warm).append(1000 * (perf_counter()-start))
            assert r.evidence.status == "unknown" and not r.evidence.identity
            counts["held_unknown"] += 1
            assert r.route == ("deep" if k == 0 else "fast")
            if k == 0:
                fits[kind] = dict(factors=[v.factors for v in r.predictions], skipped=r.skipped)
            old = body.predict(raw)
            guesses = {
                "joint512": tip(old.features[0][1]) if old.features else None,
                "oracle_table": tip(table.get(key)),
                "single_only": read(unary, r.field),
                "spatial": tip(r.predictions[0].weights) if r.predictions else None,
            }
            for method, guess in guesses.items():
                counts["/".join([kind, condition, method, category(guess, y)])] += 1
    # Compare both learned scopes on exactly the same fresh states.
    for k, (_, _, x, _) in enumerate(examples(np.random.default_rng(seed+1), "plus", [("test", 5)])):
        for kind, other in [("plus", "minus"), ("minus", "plus")]:
            raw = packet(f"held{k}", scope=other, version=SPATIAL_QUERY,
                         micro=micro(x), levels=LEVELS, cue64=ZERO)
            pred = body.spatial(raw).predictions
            got = tip(pred[0].weights) if pred else None
            expected = law(int(x[A]), int(x[B]), other)
            assert got == expected
            condition = "novel" if (x[A], x[B]) == (2, 2) else "known"
            actual = category(got, law(int(x[A]), int(x[B]), kind))
            counts["/".join([kind, condition, "wrong_scope", actual])] += 1
    return dict(seed=seed, counts=dict(sorted(counts.items())), models=fits,
                costs=body.allocation(), reachable=memory(body), cold_ms=summary(cold), warm_ms=summary(warm))


def summary(values):
    return dict(n=len(values), median=round(float(np.median(values)), 6),
                p95=round(float(np.percentile(values, 95)), 6))


def event(phase, k, x, target):
    """Same parsed dataclasses as the wire panel, no Atlas timing in null trials."""
    cue = sample(x)
    return tuple(Observation(
        f"{phase}-{k}-{g}", 0, f"{phase}-{g}-{k//9}", f"e{k}", "scope", "ctx", 1,
        "predicate", "input", "output", tuple((i, w) for i, _, w in cue.rows),
        ((T, tuple(vertex(int(target)))),), True, (),
        tuple((i, level) for i, level, _ in cue.rows), ((T, 0),), phase,
    ) for g in (0, 1))


def nulls(seed):
    rng = np.random.default_rng(seed)
    counts = Counter()
    for _ in range(128):
        x = rng.integers(3, size=(72, 64))
        y = rng.integers(3, size=72)
        events = [event("fit" if k < 36 else "validate", k, x[k], y[k]) for k in range(54)]
        model = compile_chart(events, 2)
        counts["worlds"] += 1
        counts["admitted"] += int(bool(model.payload))
        counts.update(dict(model.skipped))
        for k in range(54, 72):
            counts[category(read(model, sample(x[k])), y[k])] += 1
    return dict(counts)


def holes():
    counts = Counter()
    for seed, kind, omit in product(SEEDS, ("plus", "minus"), CELLS):
        rng = np.random.default_rng(seed)
        events = [event(part, k, x, y) for k, (part, _, x, y) in enumerate(
            examples(rng, kind, [("fit", 4), ("validate", 3)], omitted=omit))]
        model = compile_chart(events, 2)
        for _ in range(5):
            x = rng.integers(3, size=64)
            x[A], x[B] = omit
            counts[category(read(model, sample(x)), law(*omit, kind))] += 1
    return dict(counts)


def dense():
    """Simultaneous 64 x 64 recovery with ordinal transfers. Additional stress panel."""
    rng = np.random.default_rng(814031)
    body = KnowledgeBody("dense", ["left", "right", "held"], {"give": ("agent", "patient")})
    first = rng.permutation(64)
    second = np.roll(first, 1)
    def make(k):
        x = rng.integers(3, size=64)
        levels = rng.integers(64, size=64)
        if k in (0, 1):
            levels[:] = 63*k
        def axis(v):
            return dict(zip(LABELS, map(int, v), strict=True))
        return x, axis(levels), (x[first] - x[second]) % 3, axis(63-levels[first])
    for k in range(30):
        x, levels, y, target = make(k)
        phase = "fit" if k < 18 else "validate"
        for g in range(2):
            raw = witness(f"{k}-{g}", f"{phase}-{g}", event=f"d{k}",
                          version=SPATIAL_EVENT, partition=phase, left="left", right="right",
                          before=micro(x), before_levels=levels,
                          after=micro(y), after_levels=target)
            body.write(raw)
    timings, results = [], Counter()
    for k in range(32):
        x, levels, y, target = make(30+k)
        cue = packet("held", micro=micro(x), levels=levels, version=SPATIAL_QUERY, cue64=ZERO)
        start = perf_counter()
        r = body.spatial(cue)
        timings.append(1000*(perf_counter()-start))
        assert r.evidence.status == "unknown"
        assert body.read(cue, exhaustive=True) == type(r.evidence)(
            r.query_sha, "unknown", "scan", 60)
        got = {p.facet: p for p in r.predictions}
        for j, label in enumerate(LABELS):
            p = got.get(label)
            winner = tip(p.weights) if p else None
            level = round(p.level) if p and p.level is not None else None
            results["triangle_" + category(winner, y[j])] += 1
            results["level_" + category(level, target[label])] += 1
        results.update(dict(r.skipped))
    assert body.restore(body.snapshot()).spatial_current(cue, r)
    return dict(seed=814031, fresh=dict(results), cost=body.allocation(),
                compressed_journal_bytes=len(body.snapshot()), input_bytes=len(r.field.pack()),
                reachable=memory(body),
                hot_ms=summary(timings[1:]), cold_ms=round(timings[0], 3),
                active_outputs=len(r.predictions), skipped=r.skipped)


def decision(scores):
    return {i for i, p in enumerate(scores) if max(scores) - p <= 1e-5}


def precision():
    """Evaluate boundary mixtures separately from ordinary interior queries."""
    rng = np.random.default_rng(814037)
    tables = {i: (3, rng.dirichlet(np.ones(9)).reshape(3, 3)) for i in range(64)}
    ref, raw, cert = (pack(tables, c) for c in ("joint512", "guarded", "certified"))
    sizes = {c.codec: len(c.payload) for c in (ref, raw, cert)}
    counts = Counter()
    times = {c.codec: [] for c in (ref, raw, cert)}

    def compare(i, weights, reverse, name):
        q = ((i, tuple(weights)),)
        truth, = ref.predict(q, reverse=reverse)
        raw_pred, = raw.predict(q, reverse=reverse)
        safe, = cert.decisions(q, reverse=reverse)
        actual = decision(truth[1])
        assert actual <= set(safe.candidates)
        assert np.max(np.abs(np.subtract(safe.distribution, truth[1]))) <= safe.error_bound
        counts[name+"/n"] += 1
        counts[name+"/guarded_different"] += int(decision(raw_pred[1]) != actual)
        counts[name+"/certified_refused"] += int(len(safe.candidates) != 1)
        counts[name+"/reference_tie"] += int(len(actual) != 1)

    for reverse in [False, True]:
        for i in tables:
            for w in rng.dirichlet(np.ones(3), size=16):
                compare(i, w, reverse, "interior")
            _, _, j = ref.row(i)
            j = j.T if reverse else j
            p = j / j.sum(1, keepdims=True)
            for a, b in [(0, 1), (0, 2), (1, 2)]:
                # Along each edge, solve each class tie analytically.
                for s, t in [(0, 1), (0, 2), (1, 2)]:
                    d, e = p[a, s]-p[a, t], p[b, s]-p[b, t]
                    if d*e >= 0:
                        continue
                    w = np.zeros(3)
                    w[a], w[b] = e/(e-d), d/(d-e)
                    if len(decision(w @ p)) > 1:
                        compare(i, w, reverse, "boundary")
        for _ in range(32):
            q = tuple((i, tuple(rng.dirichlet(np.ones(3)))) for i in tables)
            for c in (ref, raw, cert):
                start = perf_counter()
                c.predict(q, reverse=reverse)
                times[c.codec].append(1000 * (perf_counter()-start))
    return dict(seed=814037, sizes=sizes, counts=dict(counts),
                full_query_ms={k: summary(t) for k, t in times.items()})


def screen_control():
    """Unpruned compilation on identical dense evidence. No admission changes."""
    from unittest.mock import patch

    def exhaustive(x, y, w, indices, pairs, baseline):
        varies = np.max(np.abs(x - x[:1]), axis=0) > 1e-8
        codes = [i+d for i in indices for d in (0, 64, 128) if varies[i+d]]
        return np.array([(a, b) for a in codes for b in [-1, *codes]
                         if b == -1 or (pairs and a % 64 < b % 64)], dtype=int)

    with patch.object(spatial, "_screen", exhaustive):
        return dense()


def run():
    return dict(python=platform.python_version(), numpy=np.__version__,
                panels=[panel(s) for s in SEEDS], nulls=nulls(810113), fresh_nulls=nulls(810127), holes=holes(),
                dense=dense(), unpruned=screen_control(), precision=precision())


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))

"""Reproduce the detached HKB-03 relation panels. One CPU thread, no checkpoint."""
from __future__ import annotations

import json
import platform
from collections import Counter
from time import perf_counter

import numpy as np

from .benchmark import _size
from .contract import decode, encode
from .relation_example import SCHEMA, compile_space, fixture, full_fixture, graph, population
from .relation_learning import Pair, distribution, learn
from .relation_flow import distributed
from .relations import _catalog, _facts

SEEDS = (9031, 9041, 9043)


def _cost(body, space):
    seen = set()
    body_bytes = _size(body, seen)
    space_bytes = _size(space, seen)
    return dict(space.allocation(), journal_bytes=len(body.dumps()),
                reachable_body=body_bytes, additional_reachable_space=space_bytes)


def _baselines(space):
    body = space._body
    facts, _ = _facts(body, space.location, tuple(SCHEMA))
    _, samples, _ = _catalog(facts, ("link",))
    raw = []
    for op in space.fits:
        left, right = [
            [Pair(space._profiles[x], space._profiles[y], groups)
             for x, y, groups in samples[op, part]] for part in ("fit", "validate")
        ]
        raw.append(learn(len(space.axes), left, right, rounds=0))
    return dict(cooccurrence_tv=[r.mean_tv for r in raw],
                constant_prior_tv=[r.constant_tv for r in raw],
                cooccurrence_admitted=sum(r.kernel is not None for r in raw))


def _codes(space):
    return {op: dict(status=r.status, train=r.train, validation=r.validation,
                     iterations=r.iterations, mean_tv=r.mean_tv, worst_tv=r.worst_tv,
                     nnz=int(r.kernel.arrays()[0][-1]) if r.kernel else 0)
            for op, r in space.fits.items()}


def _measure(body, space, answers):
    known = set(space._profiles.values())
    first_hops = {r.left for _, r in body._active.values() if r.predicate in space.fits}
    counts = Counter()
    timings, errors = [], []
    for src, path, goal in answers:
        # Never pass the endpoint, its profile, or any intermediate id to predict.
        assert src not in first_hops and goal not in first_hops
        start = perf_counter()
        pred = space.predict(src, path)
        timings.append((perf_counter() - start) * 1e6)
        result = ("correct" if pred.choice == goal else
                  "wrong" if pred.choice is not None else "abstain")
        counts[f"{len(path)}hop/{result}"] += 1
        counts["no_first_edge"] += 1
        counts["identity_baseline_correct"] += int(src == goal)
        if pred.state:
            wanted = distribution(len(space.axes), space._profiles[goal])
            errors.append(float(np.abs(pred.state - wanted).sum() / 2))
        if len(path) == 2:
            wrong = space.predict(src, path[::-1])
            counts["reordered_correct"] += int(wrong.choice == goal)
            counts["reordered_wrong"] += int(wrong.choice is not None and wrong.choice != goal)
        for k in range(1, len(path)):
            part = space.predict(src, path[:k])
            counts["prefixes"] += 1
            if part.state:
                # The fixture excludes intermediate profiles. This checks how a
                # greedy reader that requires a concrete id after each hop behaves.
                active = tuple(map(int, np.flatnonzero(np.asarray(part.state) > 1e-4)))
                counts["named_prefix"] += int(active in known)
            counts["accepted_prefix"] += int(part.choice is not None)
    matches = {}
    for path in [("a", "b"), ("b", "a")]:
        result = space.identify(path)
        matches["".join(path)] = dict(choice=result.choice, status=result.status,
                                      ranking=result.ranking)
    return dict(outcomes=dict(counts), paths=len(answers), discovery=matches,
                measured_states=len(errors), max_tv=max(errors, default=None),
                mean_tv=float(np.mean(errors)) if errors else None,
                us_median=float(np.median(timings)), us_p95=float(np.percentile(timings, 95)))


def _replacement(body, packets, space, answers):
    """Replace the entire law A by B using current external witnesses, then restore."""
    rows = list(map(decode, packets))
    target = {r["left"]: r["right"] for r in rows if r["predicate"] == "b"}
    edits = [r for r in rows if r["predicate"] == "a"]
    prev = space
    updates = []
    for rev in (1, 2):
        for r in edits:
            y = target[r["left"]] if rev == 1 else r["right"]
            body.write(encode(dict(r, revision=rev, right=y)), expected_prior=rev-1)
        assert prev.predict(answers[0][0], answers[0][1]).status == "stale"
        new = prev.refresh()
        assert new.reused == ("b", "c", "d")
        assert all(new.fits[p] is prev.fits[p] for p in new.reused)
        reference = space.fits["b" if rev == 1 else "a"].kernel
        assert np.array_equal(new.fits["a"].kernel.dense(), reference.dense())
        updates.append(dict(revision=rev, reused=new.reused,
                            correct=sum(new.predict(src, path).choice == end
                                        for src, path, end in answers)))
        prev = new
    raw = body.snapshot()
    restored = compile_space(body.restore(raw), width=space.width)
    assert restored.generation == prev.generation and restored.fits == prev.fits
    assert all(restored.predict(src, path) == prev.predict(src, path)
               for src, path, _ in answers)
    return dict(writes=2 * len(edits), updates=updates, cold_replay=len(answers),
                snapshot_bytes=len(raw))


def panel(seed, width):
    ids, raw, held = full_fixture(seed, width) if width > 24 else fixture(seed, large=True)
    body = graph(ids, raw)
    started = perf_counter()
    space = compile_space(body, width=max(256, width))
    elapsed = (perf_counter()-started)*1000
    assert len(space.axes) == width
    data = dict(seed=seed, active=width, generation=space.generation, build_ms=elapsed,
                cost=_cost(body, space), operators=_codes(space), controls=_baselines(space),
                test=_measure(body, space, held))
    if seed == SEEDS[0] and width == 256:
        data["change"] = _replacement(body, raw, space, held)
    return data


def _intersection(train, trans):
    """Strong exact-set baseline for the permutation fixture only."""
    possible = [None] * len(trans)
    for row in train:
        for i in row.source:
            possible[i] = (set(row.target) if possible[i] is None
                           else possible[i].intersection(row.target))
    return sum(int(p == {int(trans[i])}) for i, p in enumerate(possible))


def stress(seed, width):
    """Independent random graph profiles at estimator level. No Atlas timing."""
    rng = np.random.default_rng(seed + width)
    perm = rng.permutation(width)
    rows = population(rng, width, 4, 8)
    clean, valid = [], []
    for i, x in enumerate(rows):
        phase = "train" if i < 6*width//4 else "validate"
        pair = Pair(tuple(map(int, x)), tuple(map(int, perm[x])), (phase+"a", phase+"b"))
        (clean if phase == "train" else valid).append(pair)

    def shuffle(data, rate):
        labels = np.arange(len(data))
        use = rng.choice(len(data), size=round(rate * len(data)), replace=False)
        labels[use] = np.roll(use, 1)
        return [Pair(x.source, data[j].target, x.groups) for x, j in zip(data, labels)]

    null = Counter()
    for _ in range(8):
        result = learn(width, shuffle(clean, 1.), shuffle(valid, 1.))
        null[result.status] += 1
    noise = []
    for rate in (0., .05, .15, .30):
        training = shuffle(clean, rate)
        result = learn(width, training, valid)
        correct = None
        if result.kernel is not None:
            rows = result.kernel.dense()
            correct = sum(int(row[j] > np.partition(row, -2)[-2] + 1e-5)
                          for row, j in zip(rows, perm, strict=True))
        noise.append(dict(rate=rate, status=result.status, mean_tv=result.mean_tv,
                          worst_tv=result.worst_tv, top_correct=correct,
                          intersection_correct=_intersection(training, perm)))
    return dict(seed=seed, width=width, shuffled=dict(null), corrupted_training=noise)


if __name__ == "__main__":
    print(json.dumps(dict(python=platform.python_version(), numpy=np.__version__,
                          panels=[panel(s, n) for s in SEEDS for n in (24, 256, 512)],
                          distributed=[distributed(s, n) for s in SEEDS for n in (256, 512)],
                          stress=[stress(s, n) for s in SEEDS for n in (256, 512)]),
                     indent=2, allow_nan=False))

"""Detached continuous-transfer panels. One BLAS thread, no checkpoint."""
import json
import platform
from time import perf_counter_ns

import numpy as np

from .bound_world import FACETS, HOME, read_packet, record
from .contract import LABELS, decode, encode
from .isometry import fit, state
from .transport_world import World, PATHS, SEEDS, TRAIN, prediction, samples

EPS = 1e-7


def _stats(errors):
    answered = [v for v in errors if v is not None]
    return dict(correct=sum(v < EPS for v in answered), wrong=sum(v >= EPS for v in answered),
                refused=len(errors)-len(answered), worst=max(answered, default=None))


def _baselines(w, laws):
    """Same actual witnessed rows, noise included. Fit never sees held pairs."""
    models = {}
    for link in laws.links:
        op = link.predicate
        # The generator's maps/inputs never enter a baseline.
        rows = [r for _, r in w.body._active.values() if r.predicate == op]
        pairs = {r.before: r.after for r in rows if r.partition == "fit"}
        check = {r.before: r.after for r in rows if r.partition == "validate"}

        def flat(fields):
            return np.array([[p for _, triad in f for p in triad] for f in fields]) - 1/3

        x, y = flat(pairs), flat(pairs.values())
        # Exactly the same consensus, rank limits, Procrustes & validation,
        # zero padded so the same numerical implementation can be used.
        def padded(a):
            return np.pad(a, ((0, 0), (0, 256-a.shape[1])))

        transfer = fit(padded(x), padded(y), padded(flat(check)), padded(flat(check.values())))
        a, b = np.frombuffer(transfer.factors, "<f8").reshape(2, 256, transfer.rank)[:, :x.shape[1]]
        models[op] = (x, y, np.linalg.lstsq(x, y, rcond=1e-10)[0], a.copy(), b.copy())
    return models


def _flat(models, z, path, mode):
    for op in path:
        x, y, linear, a, b = models[op]
        if mode == "linear":
            z = z @ linear
        elif mode == "matched":
            z = (z @ a) @ b.T
        elif mode == "nearest":
            z = y[np.argmin(np.linalg.norm(x-z, axis=1))]
        elif mode == "marginal":
            z = y.mean(axis=0)
        else:
            raise AssertionError(mode)
    return z


def _time(start):
    return (perf_counter_ns()-start)/1e6


def _error(y, want):
    return float(np.linalg.norm(y-want))


def panel(seed, width, rate):
    w = World(seed, noise=rate)
    start = perf_counter_ns()
    relations = w.acquire(width)
    build_ms = _time(start)
    assert not relations.denied
    models = _baselines(w, relations)
    sizes = dict(observer=relations.memory.allocation(), journal=len(w.body.dumps()),
                 factors=sum(len(k.move.factors) for k in relations.links),
                 dense_factors=sum(2*width*k.move.rank*8 for k in relations.links),
                 metadata=len(relations.metadata())+len(relations.generation),
                 exported_receipts=sum(len(encode(relations.receipts(op))) for op in "ab"),
                 flat_factors=sum(a.nbytes+b.nbytes for _, _, _, a, b in models.values()),
                 flat_linear=sum(m[2].nbytes for m in models.values()))
    costs, scores = {}, {}
    same_query = []
    for path in PATHS:
        errors = {k: [] for k in ("distributed", "inverse", "matched", "linear",
                                   "nearest", "marginal", "shuffled_order")}
        for x, q in zip(w.inputs, w.queries, strict=True):
            want = w.truth(x, path)
            recovered = None
            for mode in ("distributed", "inverse", "shuffled_order"):
                order = path[1:] + path[:1] if mode == "shuffled_order" else path
                start = perf_counter_ns()
                f = relations.read(q, tuple(order), inverse=mode == "inverse")
                costs.setdefault(mode, []).append(_time(start))
                goal = w.truth(x, path, inverse=True) if mode == "inverse" else want
                errors[mode].append(_error(prediction(f), goal) if f.status == "inferred" else None)
                if mode == "distributed" and f.status == "inferred":
                    recovered = f.recovered
                    same_query.append(len(f.wire()))
            # Oracle-free field decoding. These controls skip page/authority checks.
            raw = recovered
            z = np.asarray([p for _, _, triad in raw.rows for p in triad]) - 1/3
            for mode in ("matched", "linear", "nearest", "marginal"):
                start = perf_counter_ns()
                got = _flat(models, z, path, mode)
                costs.setdefault(mode, []).append(_time(start))
                errors[mode].append(_error(got, want))
        scores[path] = {k: _stats(v) for k, v in errors.items()}
    return dict(seed=seed, width=width, noise=rate, train=TRAIN, costs=sizes, build_ms=build_ms,
                median_ms={k: float(np.median(v)) for k, v in costs.items()},
                max_wire_bytes=max(same_query), paths=scores,
                retained={x.predicate: x.move.retained for x in relations.links})


def intervention(seed, width):
    w = World(seed, 4)
    a = w.acquire(width)
    q = w.queries[0]
    path = ("a", "b")
    first = a.read(q, path)
    initial = prediction(first)
    protected = [prediction(a.read(p, ("b",))) for p in w.queries]
    # A same-value replay and writes on a separate chart must not alter content.
    raw = next(w.packets("a", "a", "initial"))
    assert w.body.write(raw, expected_prior=0).operation == "replay"
    assert a.current() and a.read(q, path) == first
    for raw in w.packets("a", "replacement", "other", place=(HOME[0], "other", HOME[2])):
        w.body.write(raw)
    sham = a.refresh()
    assert all(x is y for x, y in zip(sham.links, a.links, strict=True))
    assert _error(prediction(sham.read(q, path)), initial) < EPS
    # Change only evidence for a. Old materialized pages and the b link can be reused.
    old_bytes = len(w.body.dumps())
    w.replace("replacement", "second")
    assert sham.read(q, path).status == "stale"
    start = perf_counter_ns()
    b = sham.refresh()
    refresh_ms = _time(start)
    delta = len(w.body.dumps()) - old_bytes
    second = b.read(q, path)
    altered = prediction(second)
    assert first.theta == second.theta and first.facts == second.facts
    assert a.memory.generation == b.memory.generation and a.generation != b.generation
    assert _error(altered, w.truth(w.inputs[0], path, changed=True)) < EPS
    assert _error(initial, altered) > EPS
    assert b.links[1] is a.links[1] and b.links[0] is not a.links[0]
    assert all(_error(prediction(b.read(p, ("b",))), v) < EPS
               for p, v in zip(w.queries, protected, strict=True))
    w.replace("a", "return")
    c = b.refresh()
    restored = prediction(c.read(q, path))
    assert c.theta == b.theta and _error(restored, initial) < EPS
    assert all(_error(prediction(c.read(p, ("b",))), v) < EPS
               for p, v in zip(w.queries, protected, strict=True))
    # A new corroborated observation, with no change to the relation operators.
    x = samples(np.random.default_rng(seed+100), 1, .12)[0]
    record(w.body, "new", "extra", w.field(x))
    new = c.refresh()
    assert _error(prediction(new.read(read_packet("extra"), path)), w.truth(x, path)) < EPS
    assert new.links[0] is c.links[0] and new.theta == c.theta
    # Independent contrary report on an existing occurrence.
    raw = decode(next(w.packets("a", "replacement", "return")))
    raw.update(source="adversarial", group="contrary")
    pin = w.body.write(encode(raw)).receipt
    disputed = new.refresh()
    assert disputed.read(q, path).status == "unqualified_relation"
    assert disputed.read(q, ("b",)).status == "inferred"
    w.body.revoke(pin)
    repaired = disputed.refresh()
    assert _error(prediction(repaired.read(q, path)), initial) < EPS
    w.body.revoke(w.pins["a"][0])
    revoked = repaired.refresh()
    assert revoked.read(q, path).status == "unqualified_relation"
    assert revoked.read(q, ("b",)).status == "inferred"
    try:
        w.body.write(first.wire())
    except ValueError:
        pass
    else:
        raise AssertionError("self-confirmation")
    return dict(seed=seed, width=width, theta=first.theta, observed_memory=a.memory.generation,
                generations=[k.generation for k in (a, b, c)], journal_delta=delta,
                refresh_ms=refresh_ms, protected=2*len(protected), new_subject=True,
                replay=True, foreign_context=True, disputed=True, revoked=True, self_blocked=True,
                stale_blocked=True, frozen_old_error=_error(initial, altered),
                changed_error=_error(altered, w.truth(w.inputs[0], path, changed=True)),
                restored_error=_error(restored, initial), example_facet=LABELS[FACETS[0]],
                abc=[list((x+1/3)[:3]) for x in (initial, altered, restored)])


if __name__ == "__main__":
    print(json.dumps(dict(python=platform.python_version(), numpy=np.__version__, threshold=EPS,
                          panels=[panel(s, n, r) for s in SEEDS for n in (256, 512)
                                  for r in (0., .15)],
                          interventions=[intervention(s, n) for s in SEEDS for n in (256, 512)]),
                     indent=2, allow_nan=False))

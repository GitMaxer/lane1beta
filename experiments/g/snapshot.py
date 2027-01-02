"""Cross-module validation and separately instrumented memory and latency."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import gc
import json
from time import perf_counter_ns
import tracemalloc

import numpy as np
from hkb.connectome import Builder, Connectome
from hkb.coordinates import Axis
from hkb.core import digest
from goa.atlas import Interpreter, LocalCache, State, Question, Term
from goa.transport import Bridge, Anchors
from goa.discovery import investigate, interpret, Case
from experiments.u13.demo import example
from .search import make_graph, sample, AXES
from .drum import topology, make, TOL


def trace():
    decision, _, report = example()
    b = Builder()
    readings, events, children = b.audit(decision)
    graph = b.freeze()
    paths = []
    for i in sorted(report.credited):
        key = children[decision.explain(i)["child"]]
        route = readings[i], events[i], key
        if graph.path(readings[i], key) != route or graph.path(key, readings[i]) != route[::-1]:
            raise AssertionError("incorrect collision path")
        paths.append(route)
    source = next(iter(sorted(decision.family.archive.opening.origin.groups)))
    revoked = graph.without(source)
    return dict(objections=len(events), children=len(children), traced=len(paths),
                available_after_withdrawal=sum(revoked.active(k) for k in children.values()),
                path=paths[0], pin=graph.version)


def drums():
    seed, p = 24002, 360.
    b = Builder()
    chart = topology(2*seed, (p,))
    drum = b.register("machine", "winch", "drum")
    domains = []
    for goal in ("phase", "lift"):
        blocks = [make(seed, p, goal, j) for j in range(3)]
        study = investigate(chart, blocks[0], tolerance=TOL).verify(blocks[1]).verify(blocks[2])
        domain = b.bind("task", [("machine", drum)], [goal, "degrees", chart.key])
        study.record(b, domain)
        domains.append(domain)
    graph = b.freeze()
    full = Case("one_turn", tuple(i % 360 for i in range(0, 361, 12)), 0., 0)
    missing = Case("gap", (0.,)+(None,)*29+(0.,), 0., 0)
    values = [interpret(graph, d, x, State(3)) for x in (full, missing) for d in domains]
    old = graph.without(f"{seed}/lift/1")
    if ([v.status for v in values] != ["prediction"]*3+["missing_history"] or
            abs(values[1].value-360) > TOL or values[0].value != 0 or
            interpret(old, domains[1], full, State(3)).status != "missing" or
            interpret(old, domains[0], full, State(3)).status != "prediction"):
        raise AssertionError(values)
    return [asdict(v) for v in values]


def projection(seed):
    rng = np.random.default_rng(seed)
    a = Axis("cartesian", "v1", "line", "m", 3)
    b = Axis("rotated", "v3", "line", "m", 2)
    versions = tuple(digest(asdict(axis)) for axis in (a, b))
    transform = np.linalg.qr(rng.normal(size=(2, 2)))[0]

    def anchors(name, n, scale):
        x = rng.uniform(-scale, scale, size=(n, 2))
        left = np.column_stack((x, np.zeros(n)))
        return Anchors(tuple(name+str(i) for i in range(n)), tuple(map(tuple, left)),
                       tuple(map(tuple, x@transform+1)), (name,))

    mapping = Bridge.fit(versions, anchors("lab", 24, 2), anchors("audit", 12, 1))
    build = Builder()
    query = build.register("test", "query", "point")
    reference = rng.uniform(-.2, .2, 2)
    a.attach(build, query, (*reference, 0), sources=("q",))
    points = rng.uniform(-1, 1, (20, 2))
    ids = []
    for i, point in enumerate(points@transform+1):
        ids.append(build.register("test", str(i), "point"))
        b.attach(build, ids[-1], point, sources=("hidden",))
    graph = build.freeze()
    engine = Interpreter()
    goal = Question("near", "spatial", (Term(b),))

    def read(g):
        return engine.rank(g, goal, State(1), query, ids, bridge=(a, b, mapping))

    return dict(correct=read(graph).best == ids[np.argmin(np.linalg.norm(points-reference, axis=1))],
                residual=mapping.error, revoked=read(graph.without("audit")).status)


def identities():
    b = Builder()
    for i in range(64):
        key = b.register("objects", str(i), "record")
        b.alias("dictionary", f"word{i}", key, "original")
        b.alias("dictionary", f"synonym{i}", key, "original")
        if i % 2:
            other = b.register("foreign", str(i), "record")
            b.alias("dictionary", f"word{i}", other, "foreign")
    graph = b.freeze()
    changed = graph.without("foreign")
    def lookup(g, prefix, i):
        return g.resolve("dictionary", prefix+str(i))

    return dict(ambiguous=32, wrong_merges=sum(lookup(graph, "word", i) is not None
                for i in range(1, 64, 2)), restored=sum(
                lookup(changed, "word", i) == lookup(graph, "synonym", i) for i in range(64)))


def isolation():
    _, graph, ids = make_graph(sample(np.random.default_rng(945), 64), {}, "job")
    goals = [Question("job", f"context{i}", (Term(a),)) for i, a in enumerate(AXES[:2])]
    shared = Interpreter()
    def read(i):
        return shared.rank(graph, goals[i % 2], State(1), ids[0], ids[1:])
    expected = [read(i) for i in range(2)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(read, range(128)))
    return dict(total=len(results), isolated=sum(v == expected[i % 2] for i, v in enumerate(results)),
                distinct_choices=len({p.best for p in expected}))


def run():
    frames = [projection(i) for i in range(27800, 27832)]
    return dict(u13=trace(), identity=identities(), same_snapshot=drums(), contexts=isolation(),
                alignment=dict(held=len(frames), correct=sum(x["correct"] for x in frames),
                    largest=max(x["residual"] for x in frames),
                    revoked=sum(x["revoked"] == "unsupported_frame" for x in frames)))


def timings():
    gc.collect()
    n = 512
    data = sample(np.random.default_rng(26500), n)
    tracemalloc.start()
    start = perf_counter_ns()
    _, graph, ids = make_graph(data, {}, "job")
    built = (perf_counter_ns()-start)/1e6
    live, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    packed = graph.pack()
    if Connectome.unpack(packed, expected=graph.version).pack() != packed:
        raise AssertionError("checkpoint drift")
    q = Question("job", "lab", tuple(map(Term, AXES)))
    state = State(3)
    timings = {}
    baseline = None
    for cache in (0, 4096):
        engine = Interpreter(LocalCache(cache))
        latency = []
        for i in range(101):
            start = perf_counter_ns()
            answer = engine.rank(graph, q, state, ids[0], ids[1:65])
            latency.append((perf_counter_ns()-start)/1e6)
            if baseline is not None and answer != baseline:
                raise AssertionError("cached output drift")
            baseline = answer
        timings["cached" if cache else "uncached"] = dict(first_ms=latency[0],
            p50_ms=float(np.median(latency[1:])), p95_ms=float(np.percentile(latency[1:], 95)),
            hits=engine.cache.hits, misses=engine.cache.misses)
    # A single targeted withdrawal leaves the postings shared and unrelated reads intact.
    b = Builder(graph)
    stamp = b.bind("note", [("target", ids[90])], "extra", ("revision",))
    b.bind("hypothesis", [("input", stamp)], "child")
    extended = b.freeze()
    start = perf_counter_ns()
    revoked = extended.without("revision")
    cost = (perf_counter_ns()-start)/1e3
    before = engine.cache.misses
    ranked = engine.rank(revoked, q, state, ids[0], ids[1:65])
    return dict(entities=n, records=len(graph.rows), build_ms=built, packed_bytes=len(packed),
                current_bytes=live, peak_bytes=peak, allocated_per_item=live/n,
                packed_per_item=len(packed)/n, timing=timings, withdrawal_us=cost,
                disabled=len(revoked.blocked), new_decodes=engine.cache.misses-before,
                unchanged=ranked.ranked == baseline.ranked)


if __name__ == "__main__":
    print(json.dumps(dict(validation=run(), costs=timings()), indent=2, allow_nan=False))

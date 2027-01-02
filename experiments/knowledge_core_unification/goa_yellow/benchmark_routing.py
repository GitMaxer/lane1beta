"""Reproducible detached graph benchmark; no native HKB or chemistry claims.

Every graph result is independently verified against exhaustive typed-path
truth on immutable source-scoped fixtures. Costs are charged bucket probes
and edge inspections, not synthetic rewards. FIT/CAL/HELD graph families
are disjoint. All policies get exactly the same per-query cap and budgets.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from random import Random
from statistics import mean
import json
from typing import Iterable

try:
    from .adaptive_routing import (
        AdaptiveRouter, Feedback, Mode, Observation, Offer, Signals,
        WorkLedger, WorkQuota,
    )
except ImportError:
    from adaptive_routing import (
        AdaptiveRouter, Feedback, Mode, Observation, Offer, Signals,
        WorkLedger, WorkQuota,
    )


@dataclass(frozen=True)
class Fact:
    fact_id: int
    left: str
    role: str
    right: str
    source: str
    context: str
    version: int
    positive: bool


@dataclass(frozen=True)
class Query:
    left: str
    roles: tuple[str, ...]
    right: str
    source: str
    context: str
    novel_context: bool


@dataclass(frozen=True)
class Result:
    status: str
    path: tuple[int, ...] = ()
    max_depth: int = 0
    buckets: int = 0
    edges: int = 0
    accepted: int = 0
    conflicts: int = 0

    @property
    def terminal(self) -> bool:
        return self.status in {"proved", "no_proof_complete", "direct_conflict"}


@dataclass(frozen=True)
class Fixture:
    group: str
    task_id: int
    family: str
    facts: tuple[Fact, ...]
    query: Query
    budget: int


@dataclass(frozen=True)
class Edge:
    fact: Fact
    conflict: bool


@dataclass(frozen=True)
class Index:
    buckets: dict[tuple[str, str, str, str], tuple[Edge, ...]]


# Published benchmark parameters, fixed before running the held comparisons.
OFFERS = {
    Mode.FAST: Offer(Mode.FAST, 12),
    Mode.LOCAL: Offer(Mode.LOCAL, 24),
    Mode.STRUCTURAL: Offer(Mode.STRUCTURAL, 64),
    Mode.DEEP: Offer(Mode.DEEP, 160),
}
BUDGETS = (12, 24, 48, 96, 160)
FIT_SEEDS = (41011, 41017, 41023, 41039)
CAL_SEEDS = (42013, 42017, 42023)
HELD_SEEDS = (43003, 43013, 43019, 43037)
FAMILIES = ("direct", "chain", "fanout", "missing", "conflict", "scope", "reconvergent")
POLICIES = ("fast", "local", "structural", "deep", "sequential", "rule", "random", "adaptive")


def index_fixture(facts: Iterable[Fact]) -> Index:
    """HKB-like upstream immutable index; latest source/version resolution.

    Fixture builds this once, shared by every policy; indexing cost and memory
    are explicitly not part of per-query work. No global embedding/index claim.
    """
    latest: dict[tuple[str, str, str, str, str], list[Fact]] = {}
    for f in facts:
        key = (f.left, f.role, f.right, f.source, f.context)
        old = latest.get(key)
        if old is None or old[0].version < f.version:
            latest[key] = [f]
        elif old[0].version == f.version:
            old.append(f)
    buckets: dict[tuple[str, str, str, str], list[Edge]] = {}
    for facts_at_version in latest.values():
        pos = [f for f in facts_at_version if f.positive]
        if not pos:
            continue
        f = min(pos, key=lambda x: x.fact_id)
        key = (f.left, f.role, f.source, f.context)
        conflict = any(not x.positive for x in facts_at_version)
        buckets.setdefault(key, []).append(Edge(f, conflict))
    # Fact ID order: no target label ranking.
    return Index({key: tuple(sorted(edges, key=lambda e: e.fact.fact_id)) for key, edges in buckets.items()})


def oracle(fixture: Fixture) -> tuple[set[tuple[int, ...]], bool]:
    """Independent exhaustive typed-path verifier; does not use Index/search."""
    q = fixture.query
    facts = tuple(f for f in fixture.facts if f.source == q.source and f.context == q.context)
    eligible = []
    direct_conflict = False
    for f in facts:
        equivalent = tuple(g for g in facts if (g.left, g.role, g.right) == (f.left, f.role, f.right))
        top = max(x.version for x in equivalent)
        latest = tuple(g for g in equivalent if g.version == top)
        mixed = any(g.positive for g in latest) and any(not g.positive for g in latest)
        if mixed and len(q.roles) == 1 and (f.left, f.role, f.right) == (q.left, q.roles[0], q.right):
            direct_conflict = True
        if f.positive and f.version == top and not mixed:
            eligible.append(f)
    role_lists = [tuple(f for f in eligible if f.role == role) for role in q.roles]
    paths = set()
    for chain in product(*role_lists):
        if chain[0].left == q.left and chain[-1].right == q.right and all(a.right == b.left for a, b in zip(chain, chain[1:])):
            paths.add(tuple(f.fact_id for f in chain))
    return paths, direct_conflict


def score(result: Result, gold: tuple[set[tuple[int, ...]], bool]) -> float:
    paths, direct_conflict = gold
    if result.status == "proved":
        return float(result.path in paths)
    if result.status == "direct_conflict":
        return float(not paths and direct_conflict)
    if result.status == "no_proof_complete":
        return float(not paths and not direct_conflict)
    return 0.0


def search(index: Index, q: Query, mode: Mode, quota: WorkQuota) -> Result:
    """Actual typed query processing with explicitly charged work.

    FAST handles direct requests. LOCAL beam-limits intermediate endpoints
    and handles up to three hops. STRUCTURAL covers up to four layers.
    DEEP performs full-depth bounded typed traversal. Exhaustion, beam prune,
    and unsupported depth never yield a false certificate of absence.
    """
    max_allowed = {Mode.FAST: 1, Mode.LOCAL: 3, Mode.STRUCTURAL: 4, Mode.DEEP: len(q.roles)}[mode]
    buckets = edges = accepted = conflicts = max_depth = 0
    truncated = False
    direct_conflict = False
    def finish(status: str, path: tuple[int, ...] = ()) -> Result:
        return Result(status, path, max_depth, buckets, edges, accepted, conflicts)

    frontier = [(q.left, ())]
    for depth, role in enumerate(q.roles):
        if depth >= max_allowed:
            return finish("unresolved")
        following: list[tuple[str, tuple[int, ...]]] = []
        # Every source-role probe and edge inspection is charged before access.
        for node, prefix in frontier:
            if not quota.try_charge():
                return finish("budget")
            buckets += 1
            for edge in index.buckets.get((node, role, q.source, q.context), ()):
                if not quota.try_charge():
                    return finish("budget")
                edges += 1
                f = edge.fact
                if edge.conflict:
                    conflicts += 1
                    if len(q.roles) == 1 and f.right == q.right:
                        direct_conflict = True
                    continue
                accepted += 1
                new = prefix + (f.fact_id,)
                max_depth = max(max_depth, depth + 1)
                if depth == len(q.roles) - 1:
                    if f.right == q.right:
                        return finish("proved", new)
                else:
                    following.append((f.right, new))
        if mode == Mode.LOCAL and len(following) > 2:
            truncated = True
            following = following[:2]
        if depth < len(q.roles) - 1 and not following:
            return finish("unresolved" if truncated else "no_proof_complete")
        frontier = following
    if truncated:
        return finish("unresolved")
    return finish("direct_conflict" if direct_conflict else "no_proof_complete")


def observation(fixture: Fixture, result: Result, mode: Mode, ledger: WorkLedger) -> Observation:
    q = fixture.query
    # No verifier/answer correctness enters these features.
    evidence = result.max_depth / len(q.roles)
    s = Signals(
        uncertainty=float(not result.terminal),
        novelty=float(q.novel_context),
        complexity=min(1., (len(q.roles) - 1) / 5),
        unresolved=1. - evidence if not result.terminal else 0.,
        conflict=min(1., result.conflicts / max(1, result.edges)),
        context_fit=result.accepted / max(1, result.edges),
        branching=min(1., result.edges / max(1, result.buckets) / 8),
        evidence=evidence,
    )
    return Observation(s, mode, ledger.limit, ledger.remaining)


def make_fixture(seed: int, task_id: int, family: str, budget: int) -> Fixture:
    rng = Random(seed * 1_000_003 + task_id)
    depth = {
        "direct": 1, "chain": rng.randint(2, 5), "fanout": rng.randint(2, 5),
        "missing": rng.randint(1, 5), "conflict": rng.randint(1, 4),
        "scope": rng.randint(1, 5), "reconvergent": rng.randint(3, 5),
    }[family]
    query = Query("root", tuple(f"r{i}" for i in range(depth)), "goal", "primary", "ctx", bool(task_id % 3 == 0))
    rows: list[Fact] = []
    def add(a: str, role: str, b: str, *, source: str = "primary", context: str = "ctx", version: int = 1, positive: bool = True):
        # Distinct insertion-order IDs are assigned after shuffling so no
        # implicit oracle ranking survives generation.
        rows.append(Fact(len(rows), a, role, b, source, context, version, positive))

    nodes = ["root"] + [f"path_{i}" for i in range(1, depth)] + ["goal"]
    break_layer = rng.randrange(depth)
    for i, role in enumerate(query.roles):
        if family == "missing" and i == break_layer:
            continue
        if family == "scope" and i == break_layer:
            add(nodes[i], role, nodes[i + 1], source="alien")
            add(nodes[i], role, nodes[i + 1], context="other")
            add(nodes[i], role, nodes[i + 1], version=0)
            add(nodes[i], role, nodes[i + 1], version=1, positive=False)
        else:
            add(nodes[i], role, nodes[i + 1])
            if family == "conflict" and i == break_layer:
                add(nodes[i], role, nodes[i + 1], positive=False)
        width = rng.randint(0, 1) if family in {"direct", "chain"} else rng.randint(2, 5)
        for j in range(width):
            decoy = f"decoy_{i}_{j}"
            add(nodes[i], role, decoy)
            if i + 1 < depth and rng.random() < .8:
                add(decoy, query.roles[i + 1], f"dead_{i}_{j}")
            if family == "reconvergent" and i + 1 < depth and j == 0:
                add(decoy, query.roles[i + 1], nodes[i + 2])
    # Irrelevant source/context and topology noise increase global graph size,
    # but do not require copying all facts into a query-local graph.
    for j in range(rng.randint(10, 25)):
        add(f"other_{j}", "noise", f"other_{j + 1}")
        add("root", query.roles[0], f"alien_{j}", source="alien")
    rng.shuffle(rows)
    facts = tuple(Fact(i, f.left, f.role, f.right, f.source, f.context, f.version, f.positive) for i, f in enumerate(rows))
    return Fixture(f"family-seed-{seed}", task_id, family, facts, query, budget)


def fixtures(seeds: tuple[int, ...], repeats: int = 4) -> tuple[Fixture, ...]:
    return tuple(
        make_fixture(seed, i, family, BUDGETS[(i + seed) % len(BUDGETS)])
        for seed in seeds
        for i, family in enumerate(FAMILIES * repeats)
    )


def feedback_rows(fs: Iterable[Fixture]) -> tuple[Feedback, ...]:
    """All reachable monotonic action paths from common FAST execution.

    Feedback includes naturally exhausted and zero-quality operations. It
    does not inject synthetic labels into feature vectors or select only hits.
    """
    rows = []
    for f in fs:
        ix = index_fixture(f.facts)
        gold = oracle(f)
        def walk(prefix: tuple[Mode, ...]) -> None:
            ledger = WorkLedger(f.budget)
            result = None
            before = None
            obs = None
            for mode in prefix:
                execution = ledger.execute(OFFERS[mode], lambda quota: search(ix, f.query, mode, quota))
                result = execution.value
                after = score(result, gold)
                if obs is not None:
                    # Append only the transition at the leaf; no duplicate
                    # weighting of path prefixes during replay.
                    before = float(before)
                    final_feedback = Feedback(f.group, obs, OFFERS[mode], before, after, execution.receipt, "exhaustive_typed_path")
                before = after
                obs = observation(f, result, mode, ledger)
            if len(prefix) > 1:
                rows.append(final_feedback)
            if result.terminal:
                return
            for mode in Mode:
                if obs.eligible(OFFERS[mode]):
                    walk(prefix + (mode,))
        walk((Mode.FAST,))
    return tuple(rows)


def choose_static(policy: str, f: Fixture, obs: Observation, eligible: tuple[Mode, ...], rng: Random) -> Mode | None:
    if policy == "fast":
        return None
    if policy in {"local", "structural", "deep"}:
        target = Mode[policy.upper()]
        return target if target in eligible else None
    if policy == "sequential":
        return min(eligible) if eligible else None
    if policy == "rule":
        # Strong fixed depth-aware policy with no learned quality labels.
        target = Mode.LOCAL if len(f.query.roles) <= 3 else Mode.STRUCTURAL if len(f.query.roles) <= 4 else Mode.DEEP
        options = [mode for mode in eligible if mode >= target]
        return min(options) if options else None
    if policy == "random":
        return rng.choice((None, *eligible)) if eligible else None
    raise ValueError(policy)


def evaluate(f: Fixture, policy: str, router: AdaptiveRouter) -> dict:
    ix = index_fixture(f.facts)
    gold = oracle(f)
    ledger = WorkLedger(f.budget)
    rng = Random(int(f.group.rsplit("-", 1)[-1]) * 1009 + f.task_id)
    mode = Mode.FAST
    attempted = []
    while True:
        attempted.append(mode.name)
        result = ledger.execute(OFFERS[mode], lambda quota: search(ix, f.query, mode, quota)).value
        if result.terminal:
            break
        obs = observation(f, result, mode, ledger)
        eligible = tuple(m for m in Mode if obs.eligible(OFFERS[m]))
        if policy == "adaptive":
            next_mode = router.choose(obs, (OFFERS[m] for m in eligible)).mode
        else:
            next_mode = choose_static(policy, f, obs, eligible, rng)
        if next_mode is None:
            break
        mode = next_mode
    quality = score(result, gold)
    unsafe = result.terminal and not quality
    return {
        "group": f.group, "task_id": f.task_id, "family": f.family,
        "depth": len(f.query.roles), "cap": f.budget,
        "quality": quality, "work": ledger.used, "status": result.status,
        "unsafe": int(unsafe), "attempted": attempted, "facts": len(f.facts),
    }


def summarize(rows: list[dict]) -> dict:
    return {
        "queries": len(rows),
        "correct": int(sum(row["quality"] for row in rows)),
        "unsafe": sum(row["unsafe"] for row in rows),
        "work": sum(row["work"] for row in rows),
        "mean_work": round(mean(row["work"] for row in rows), 6),
        "cap_violations": sum(row["work"] > row["cap"] for row in rows),
        "deep_calls": sum("DEEP" in row["attempted"] for row in rows),
        "simple_expensive_calls": sum(len(row["attempted"]) > 1 for row in rows if row["depth"] == 1 and row["cap"] >= 12),
        "net_utility": round(mean(row["quality"] - .10 * row["work"] / row["cap"] for row in rows), 6),
    }


def run() -> dict:
    fit = fixtures(FIT_SEEDS)
    cal = fixtures(CAL_SEEDS)
    held = fixtures(HELD_SEEDS)
    fit_rows, cal_rows = feedback_rows(fit), feedback_rows(cal)
    router = AdaptiveRouter.fit(fit_rows, cal_rows, ridge_penalty=1., cost_penalty=.1, risk_weight=.25)
    results = {policy: [evaluate(f, policy, router) for f in held] for policy in POLICIES}
    return {
        "protocol": {"fit_seeds": FIT_SEEDS, "cal_seeds": CAL_SEEDS, "held_seeds": HELD_SEEDS,
                     "families": FAMILIES, "caps": BUDGETS, "offers": {m.name: o.max_work for m, o in OFFERS.items()},
                     "cost_units": "bucket probes + edge inspections; index built once and excluded",
                     "fit_queries": len(fit), "cal_queries": len(cal), "held_queries": len(held),
                     "fit_transitions": len(fit_rows), "cal_transitions": len(cal_rows)},
        "models": [{"mode": m.mode.name, "fit_count": m.fit_count, "cal_count": m.calibration_count,
                    "overprediction_q75": m.overprediction} for m in router.models],
        "held": {policy: summarize(rows) for policy, rows in results.items()},
        "held_by_family": {policy: {family: summarize([r for r in rows if r["family"] == family]) for family in FAMILIES}
                           for policy, rows in results.items()},
        "held_by_cap": {policy: {str(cap): summarize([r for r in rows if r["cap"] == cap]) for cap in BUDGETS}
                        for policy, rows in results.items()},
        "held_by_owner": {policy: {str(seed): summarize([r for r in rows if r["group"] == f"family-seed-{seed}"]) for seed in HELD_SEEDS}
                          for policy, rows in results.items()},
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))

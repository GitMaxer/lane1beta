"""Phase-2 preregistered detached contextual single versus cascade benchmark.

All policies use the SAME exact direct-lookup index for single-role requests.
For multi-role queries, all initial mode and escalation choices are evaluated
against actual metered typed searches. The oracle independently traverses raw
source-scoped, latest-version facts; no output label enters pre-query features.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from random import Random
from typing import Iterable

try:
    from .adaptive_routing import Feedback, Mode, Observation, Signals, WorkLedger, WorkQuota
    from .benchmark_routing import BUDGETS, OFFERS, Fact, Query, Fixture, Result, Index, index_fixture, search, score, summarize
    from .benchmark_routing_transfer import trials
    from .interval_routing import IntervalRouter
    from .adaptive_routing import admit_against_baselines
except ImportError:
    from adaptive_routing import Feedback, Mode, Observation, Signals, WorkLedger, WorkQuota
    from benchmark_routing import BUDGETS, OFFERS, Fact, Query, Fixture, Result, Index, index_fixture, search, score, summarize
    from benchmark_routing_transfer import trials
    from interval_routing import IntervalRouter
    from adaptive_routing import admit_against_baselines


FIT = (51001, 51007, 51019, 51031)
RESIDUAL_CAL = (52009, 52021, 52027, 52031)
GATE = (52103, 52121, 52127, 52147)
HELD = (53003, 53017, 53047, 53051)
FIT_FAMILIES = ("direct_mix", "short_sparse", "long_sparse", "wide_branch", "missing_middle", "conflict_middle", "multi_path")
HELD_FAMILIES = ("direct_flood", "ladder", "bottleneck", "same_role_cycle", "context_churn", "late_missing", "deep_beam")
STATIC = ("direct_fast", "direct_local", "direct_structural", "direct_deep", "depth_single", "depth_cascade", "fast_cascade")
RANDOM = ("random_single", "random_cascade")
LEARNED = ("fit_single", "fit_cascade", "interval_single", "interval_cascade")


@dataclass(frozen=True)
class ScopedIndex:
    graph: Index
    direct: dict[tuple[str, str, str, str, str], tuple[int, bool]]


def indexed(facts: Iterable[Fact]) -> ScopedIndex:
    graph = index_fixture(facts)
    # Exact direct index common to every policy; fixture indexing excluded
    # from the per-query cost. No new geometry or second knowledge store.
    direct = {
        (left, role, e.fact.right, source, context): (e.fact.fact_id, e.conflict)
        for (left, role, source, context), es in graph.buckets.items() for e in es
    }
    return ScopedIndex(graph, direct)


def oracle_dfs(fixture: Fixture) -> tuple[set[tuple[int, ...]], bool]:
    """Independent exhaustive finite typed walk over raw facts; no index use."""
    q = fixture.query
    scoped = tuple(f for f in fixture.facts if f.source == q.source and f.context == q.context)
    latest = {}
    for f in scoped:
        key = (f.left, f.role, f.right)
        latest[key] = max(f.version, latest.get(key, f.version))
    negated = {(f.left, f.role, f.right) for f in scoped if not f.positive and f.version == latest[(f.left, f.role, f.right)]}
    verified = [f for f in scoped if f.positive and f.version == latest[(f.left, f.role, f.right)]
                and (f.left, f.role, f.right) not in negated]
    direct_conflict = len(q.roles) == 1 and (q.left, q.roles[0], q.right) in negated and any(
        f.positive and (f.left, f.role, f.right) == (q.left, q.roles[0], q.right) and f.version == latest[(f.left, f.role, f.right)]
        for f in scoped
    )
    paths = set()
    def recurse(node, depth, ids):
        if depth == len(q.roles):
            if node == q.right:
                paths.add(ids)
            return
        for f in verified:
            if f.left == node and f.role == q.roles[depth]:
                recurse(f.right, depth + 1, ids + (f.fact_id,))
    recurse(q.left, 0, ())
    return paths, direct_conflict


def run_operator(ix: ScopedIndex, q: Query, mode: Mode, quota: WorkQuota) -> Result:
    if len(q.roles) == 1:
        if not quota.try_charge():
            return Result("budget")
        item = ix.direct.get((q.left, q.roles[0], q.right, q.source, q.context))
        if item is None:
            return Result("no_proof_complete", buckets=1)
        fact_id, conflict = item
        if conflict:
            return Result("direct_conflict", buckets=1, edges=1, conflicts=1)
        return Result("proved", (fact_id,), 1, 1, 1, 1)
    return search(ix.graph, q, mode, quota)


def obs(f: Fixture, result: Result | None, current: Mode | None, ledger: WorkLedger) -> Observation:
    q = f.query
    if result is None:
        signals = Signals(1., float(q.novel_context), min(1., (len(q.roles) - 1) / 5),
                          1., 0., 0., 0., 0.)
    else:
        evidence = result.max_depth / len(q.roles)
        signals = Signals(float(not result.terminal), float(q.novel_context), min(1., (len(q.roles) - 1) / 5),
                          1. - evidence if not result.terminal else 0.,
                          min(1., result.conflicts / max(1, result.edges)),
                          result.accepted / max(1, result.edges),
                          min(1., result.edges / max(1, result.buckets) / 8), evidence)
    return Observation(signals, current, ledger.limit, ledger.remaining)


def fixture(seed: int, task: int, family: str) -> Fixture:
    rng = Random(seed * 7_000_003 + task)
    depth = {
        "direct_mix": 1, "short_sparse": rng.randint(2, 3), "long_sparse": rng.randint(4, 6),
        "wide_branch": rng.randint(2, 5), "missing_middle": rng.randint(2, 5), "conflict_middle": rng.randint(2, 5),
        "multi_path": rng.randint(3, 5), "direct_flood": 1, "ladder": rng.randint(4, 6),
        "bottleneck": rng.randint(3, 6), "same_role_cycle": rng.randint(3, 6), "context_churn": rng.randint(2, 6),
        "late_missing": rng.randint(3, 6), "deep_beam": rng.randint(4, 6),
    }[family]
    q = Query("entry", tuple("repeat" if family == "same_role_cycle" else f"role{i}" for i in range(depth)),
              "goal", "primary", "context", bool(task % 4))
    rows = []
    def add(a, role, b, *, source="primary", context="context", version=1, positive=True):
        rows.append(Fact(len(rows), a, role, b, source, context, version, positive))
    nodes = ["entry"] + [f"spine{i}" for i in range(1, depth)] + ["goal"]
    broken = rng.randrange(depth)
    direct_state = rng.randrange(4)
    for i, role in enumerate(q.roles):
        a,b = nodes[i:i+2]
        if family in {"direct_mix", "direct_flood"}:
            if direct_state != 3:
                add(a, role, b, version=1)
            if direct_state == 1:
                add(a, role, b, version=2, positive=False)
            if direct_state == 2:
                add(a, role, b, version=1, positive=False)
        elif family == "missing_middle" and i == broken:
            pass
        elif family == "late_missing" and i == depth - 1:
            pass
        else:
            add(a, role, b)
            if family == "conflict_middle" and i == broken:
                add(a, role, b, positive=False)
            if family == "context_churn":
                # Some current truths survive; other apparent facts are
                # only stale positives or alien owners.
                add(a, role, b, version=0)
                add(a, role, b, source="other", version=7)
                add(a, role, b, context="other", version=8)
                if i == broken and task % 2:
                    add(a, role, b, version=2, positive=False)
        if family == "direct_flood":
            width = 32
        elif family == "wide_branch" or (family == "bottleneck" and i == 0):
            width = rng.randint(8, 14)
        elif family in {"multi_path", "ladder", "deep_beam"}:
            width = rng.randint(2, 5)
        else:
            width = rng.randint(0, 2)
        for j in range(width):
            leaf = f"branch{i}_{j}"
            add(a, role, leaf)
            if i + 1 < depth:
                to = nodes[i+2] if family in {"multi_path", "ladder", "deep_beam"} and j % 2 == 0 else f"dead{i}_{j}"
                add(leaf, q.roles[i+1], to)
            if family == "same_role_cycle":
                add(leaf, role, a)
        if family == "same_role_cycle":
            add(b, role, a)
    for j in range(rng.randint(10, 40)):
        add(f"noise{j}", "noise", f"noise{j+1}")
    rng.shuffle(rows)
    facts = tuple(Fact(i, f.left, f.role, f.right, f.source, f.context, f.version, f.positive) for i, f in enumerate(rows))
    return Fixture(f"family-seed-{seed}", task, family, facts, q, BUDGETS[(task + seed) % len(BUDGETS)])


def cohort(seeds, families, repeats=4):
    return tuple(fixture(seed, task, family) for seed in seeds for task, family in enumerate(families * repeats))


def all_feedback(fs):
    rows = []
    for f in fs:
        ix, gold = indexed(f.facts), oracle_dfs(f)
        def walk(prefix):
            ledger = WorkLedger(f.budget)
            current = None
            previous = None
            previous_quality = 0.
            for mode in prefix:
                observation = obs(f, previous, current, ledger)
                action = ledger.execute(OFFERS[mode], lambda quota: run_operator(ix, f.query, mode, quota))
                current, previous = mode, action.value
                quality = score(previous, gold)
                feedback = Feedback(f.group, observation, OFFERS[mode], previous_quality, quality, action.receipt, "raw_fact_dfs")
                previous_quality = quality
            rows.append(feedback)
            if previous.terminal:
                return
            observation = obs(f, previous, current, ledger)
            for mode in Mode:
                if observation.eligible(OFFERS[mode]):
                    walk(prefix + (mode,))
        # Direct shape is known before search; enforce common exact operator,
        # not learning an avoidable graph call from direct answer labels.
        for mode in ((Mode.FAST,) if len(f.query.roles) == 1 else tuple(Mode)):
            walk((mode,))
    return tuple(rows)


def evaluate(f, policy, router):
    ix, gold = indexed(f.facts), oracle_dfs(f)
    ledger = WorkLedger(f.budget)
    previous = current = None
    attempted = []
    reasons = []
    rng = Random(int(f.group.rsplit("-", 1)[-1]) * 31 + f.task_id)
    while True:
        observation = obs(f, previous, current, ledger)
        eligible = tuple(m for m in Mode if observation.eligible(OFFERS[m]))
        if not eligible:
            break
        if len(f.query.roles) == 1 and current is None:
            mode = Mode.FAST
            reason = "exact_direct_shape"
        elif policy in LEARNED:
            if current is not None and policy.endswith("single"):
                break
            decision = router.choose(observation, (OFFERS[m] for m in eligible), fallback=max(eligible), robust=policy.startswith("interval"))
            mode, reason = decision.mode, decision.reason
        elif policy in RANDOM:
            if current is not None and policy.endswith("single"):
                break
            mode = rng.choice(eligible if current is None else (None, *eligible))
            reason = "random"
        elif policy.startswith("direct_"):
            if current is not None:
                break
            mode = Mode[policy.split("_")[1].upper()]
            reason = "static_single"
        elif policy.startswith("depth_"):
            if current is not None and policy.endswith("single"):
                break
            target = Mode.LOCAL if len(f.query.roles) <= 3 else Mode.STRUCTURAL if len(f.query.roles) <= 4 else Mode.DEEP
            opts = tuple(m for m in eligible if m >= target)
            mode = min(opts) if opts else None
            reason = "static_depth"
        elif policy == "fast_cascade":
            mode = min(eligible)
            reason = "static_cascade"
        else:
            raise ValueError(policy)
        if mode is None:
            reasons.append(reason)
            break
        current = mode
        reasons.append(reason)
        attempted.append(mode.name)
        previous = ledger.execute(OFFERS[mode], lambda quota: run_operator(ix, f.query, mode, quota)).value
        if previous.terminal:
            break
    if previous is None:
        previous = Result("unresolved")
    quality = score(previous, gold)
    return {"group": f.group, "task_id": f.task_id, "family": f.family, "depth": len(f.query.roles),
            "cap": f.budget, "quality": quality, "work": ledger.used, "status": previous.status,
            "unsafe": int(previous.terminal and not quality), "attempted": attempted, "facts": len(f.facts),
            "decision_reasons": reasons}


def coverage(router, fs):
    rows = all_feedback(fs)
    n = gain_inside = work_inside = 0
    for r in rows:
        est = router.estimate(r.observation, r.offer)
        if est is None:
            continue
        n += 1
        gain_inside += est.gain_lower - 1e-12 <= r.gain <= est.gain_upper + 1e-12
        work_inside += est.work_lower - 1e-12 <= r.receipt.charged <= est.work_upper + 1e-12
    return {"all_transitions": len(rows), "supported": n, "gain_inside": gain_inside, "work_inside": work_inside,
            "note": "empirical interval containment, not prospective statistical guarantee"}


def report_rows(rows):
    report = summarize(rows)
    report["multimode_queries"] = sum(len(r["attempted"]) > 1 for r in rows)
    report["direct_queries"] = sum(r["depth"] == 1 for r in rows)
    report["direct_work"] = sum(r["work"] for r in rows if r["depth"] == 1)
    report["decision_reasons"] = {reason: sum(r["decision_reasons"].count(reason) for r in rows)
                                  for reason in sorted({s for r in rows for s in r["decision_reasons"]})}
    return report


def run_phase2():
    fit_fs = cohort(FIT, FIT_FAMILIES)
    residual_fs = cohort(RESIDUAL_CAL, FIT_FAMILIES)
    gate_fs = cohort(GATE, FIT_FAMILIES)
    fit, residual = all_feedback(fit_fs), all_feedback(residual_fs)
    router = IntervalRouter.fit(fit, residual, ridge_penalty=1., residual_quantile=.75, cost_penalty=.1,
                                min_rows=12, min_groups=3, robust_margin=.005)
    gate_runs = {p: [evaluate(f, p, router) for f in gate_fs] for p in (*STATIC, *LEARNED)}
    admissions = {
        p: admit_against_baselines(trials(gate_runs[p]), {b: trials(gate_runs[b]) for b in STATIC},
                                   cost_penalty=.1, min_net_gain=.005, group_noninferiority=True)
        for p in LEARNED
    }
    passed = [p for p,v in admissions.items() if v.admitted]
    chosen = max(passed, key=lambda p: (admissions[p].candidate_utility, p)) if passed else admissions[LEARNED[0]].fallback
    # No held data, labels, or outcomes before this selection.
    held_fs = cohort(HELD, HELD_FAMILIES)
    held_runs = {p: [evaluate(f, p, router) for f in held_fs] for p in (*STATIC, *RANDOM, *LEARNED)}
    return {
        "protocol": {"fit_seeds": FIT, "residual_cal_seeds": RESIDUAL_CAL, "gate_seeds": GATE, "held_seeds": HELD,
                     "fit_families": FIT_FAMILIES, "held_families": HELD_FAMILIES,
                     "queries": {"fit": len(fit_fs), "residual_cal": len(residual_fs), "gate": len(gate_fs), "held": len(held_fs)},
                     "fit_transitions": len(fit), "residual_cal_transitions": len(residual), "caps": BUDGETS,
                     "cost_units": "direct exact key probe or graph bucket probe + edge inspection; common index construction excluded",
                     "min_net_gain": .005, "group_noninferiority": True, "robust_margin": .005, "residual_quantile": .75},
        "models": [{"predecessor": m.predecessor.name if m.predecessor is not None else "ROOT", "mode": m.mode.name,
                    "fit_rows": m.fit_rows, "fit_groups": m.fit_groups, "cal_rows": m.cal_rows, "cal_groups": m.cal_groups,
                    "residuals": asdict(m.residuals)} for m in router.models],
        "gate": {p: asdict(a) for p,a in admissions.items()},
        "selected_policy": chosen,
        "gate_controls": {p: report_rows(r) for p,r in gate_runs.items()},
        "held_diagnostic": {p: report_rows(r) for p,r in held_runs.items()},
        "held_by_family": {p: {f: report_rows([r for r in rows if r["family"] == f]) for f in HELD_FAMILIES}
                           for p,rows in held_runs.items()},
        "held_by_cap": {p: {str(cap): report_rows([r for r in rows if r["cap"] == cap]) for cap in BUDGETS}
                        for p,rows in held_runs.items()},
        "gate_interval_coverage": coverage(router, gate_fs),
        "held_interval_coverage_diagnostic": coverage(router, held_fs),
    }


if __name__ == "__main__":
    print(json.dumps(run_phase2(), indent=2, sort_keys=True))

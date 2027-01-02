"""Actual HKB Map / GOA stage feedback qualification (independent synthetic owners).

No separate knowledge index: use the real upstream pinned HKB Map, actual GOA
GraphRequest extraction, live-snapshot verification and proof reasoning. The
semantic target comes from HKB's own read/inspect (direct lookup for direct
facts). Metered work is actual stage extraction + independent verification +
reasoning accounting, not simulation ticks or wall-clock energy.

Run as a package module with GOA_HKB_CORE_PATH pointing to pinned U15 core.py.
For detached development, set GOA_REPO_PATH to the GOA-yellow checkout.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
import json
import os
import sys
from collections import Counter

try:
    from . import pipeline, extraction, proofs
    from .benchmark_pipeline import load_actual, PIN
    from .adaptive_routing import AdaptiveRouter, Feedback, Mode, Observation, Offer, PolicyTrial, Signals, WorkReceipt, admit_against_baselines
    from .interval_routing import IntervalRouter
except ImportError:
    sys.path.insert(0, os.environ.get("GOA_REPO_PATH", "/workspace/scratch/b29c63c93a9b/goa-yellow"))
    from experiments.knowledge_core_unification.goa_yellow import pipeline, extraction, proofs
    from experiments.knowledge_core_unification.goa_yellow.benchmark_pipeline import load_actual, PIN
    from experiments.knowledge_core_unification.goa_yellow.adaptive_routing import AdaptiveRouter, Feedback, Mode, Observation, Offer, PolicyTrial, Signals, WorkReceipt, admit_against_baselines
    from experiments.knowledge_core_unification.goa_yellow.interval_routing import IntervalRouter


FIT = (61001, 61007, 61013, 61031)
CAL = (62003, 62011, 62017, 62039)
GATE = (62101, 62119, 62129, 62131)
HELD = (63003, 63017, 63029, 63031)
FAMILIES = ("direct", "chain2", "chain3", "chain4", "missing", "conflict", "head_collision", "stale_law")
NOVEL = ("direct_flood", "guard_true", "guard_false", "guard_conflict", "nonfunctional_branch",
         "functional_path_conflict", "competing_laws", "scope_noise", "dependent_head")
CAPS = (64, 128, 256, 512, 1024)
STATIC = ("fast_single", "local_single", "structural_single", "deep_single", "fast_cascade", "depth_single", "depth_cascade")
LEARNED = ("ridge_cascade", "fit_single", "fit_cascade", "interval_single", "interval_cascade")
RANDOM = ("random_single", "random_cascade")
FAST_MAX = 90
MIN_STAGE = 9


@dataclass(frozen=True)
class Case:
    group: str
    task: int
    family: str
    owner: str
    world: object
    query: object
    rules: tuple
    expected: tuple[str, tuple[str, ...]]
    budget: int


def make_case(h, seed: int, task: int, family: str) -> Case:
    rng = Random(seed * 3_000_017 + task)
    owner = f"actual-owner-{seed}-{task}"
    entities = {name: "node" for name in ("entry", "goal", "wrong", "yes", "no", "a", "b", "c", "alt", "side")}
    head_multi = family == "nonfunctional_branch"
    branch_multi = family in {"nonfunctional_branch", "functional_path_conflict"}
    roles = tuple(h.Role(name, "node", "node", not ((name == "head" and head_multi) or (name == "r1" and branch_multi)))
                  for name in ("head", "r1", "r2", "r3", "r4", "q1", "q2", "g", "noise"))
    depth = {"chain3": 3, "chain4": 4}.get(family, rng.choice((2, 3)) if family.startswith("guard_") else 2)
    if family in {"nonfunctional_branch", "functional_path_conflict", "competing_laws", "dependent_head"}:
        depth = 2
    path = tuple(f"r{i + 1}" for i in range(depth))
    spine = ("entry", "a", "b", "c")[:depth] + ("goal",)
    facts = []
    def add(a, role, b, *, scope="C", source=None):
        k = f"f{len(facts):04d}"
        facts.append(h.Fact(k, scope, a, role, b, source or f"s{len(facts)}"))
    # Presence of a scoped version even on deliberately missing paths.
    add("side", "noise", "side")
    for i, (a, role, b) in enumerate(zip(spine, path, spine[1:])):
        if family == "missing" and i == depth - 1:
            continue
        if family == "scope_noise" and i == depth - 1:
            add(a, role, b, scope="OTHER")
            continue
        add(a, role, b, source="training" if family == "dependent_head" else None)
        if family == "conflict" and i == depth - 1:
            add(a, role, "wrong", source="contrary")
    if family in {"direct", "direct_flood"}:
        # Direct-flood irrelevant scope rows and independent same-answer
        # support groups test the actual upstream HKB direct-read contract.
        add("entry", "head", "goal", source="direct")
        if family == "direct_flood":
            for j in range(1, 5):
                add("entry", "head", "goal", source=f"corroborating{j}")
    if family == "head_collision":
        add("entry", "head", "wrong", source="head_source")
    if family.startswith("guard_"):
        add("entry", "g", "no" if family == "guard_false" else "yes")
        if family == "guard_conflict":
            add("entry", "g", "no", source="guard_conflict")
    if branch_multi:
        add("entry", "r1", "alt")
        add("alt", "r2", "wrong")
    if family == "competing_laws":
        add("entry", "q1", "alt")
        add("alt", "q2", "wrong" if task % 2 else "goal")
    if family == "dependent_head":
        add("entry", "head", "goal", source="training")
    n_background = (128 if family == "direct_flood" else (64 if task % 2 else 0))
    for j in range(n_background):
        node = f"bg{j}"
        entities[node] = "node"
        add(node, "noise", "side", scope="OTHER")
    world = h.Map(entities, roles, tuple(facts))
    query = proofs.Query("entry", "head")
    if family in {"direct", "direct_flood"}:
        values = tuple(sorted({f.obj for f in world.lookup("C", "entry", "head")}))
        expected = ("fact", values)
        rules = ()
    else:
        law = h.Law("law", path, "head", guard=("g", "yes") if family.startswith("guard_") else None,
                    sources=("training",) if family == "dependent_head" else (),
                    fit_versions=(("C", "stale"),) if family == "stale_law" else ())
        laws = (law, h.Law("other_law", ("q1", "q2"), "head")) if family == "competing_laws" else (law,)
        oracle = h.read(world, laws, "C", "entry", budget=4096)
        expected = ("derived", tuple(oracle.values)) if oracle.status in {"supported", "dependent_match", "inferred"} else (
            ("unknown", ()) if oracle.status == "unknown" else ("refused", ()))
        rules = tuple(proofs.Rule.from_hkb(world, l, "entry") for l in laws)
    # Owner/task and cap fixed before any stage execution. No held adjustment.
    budget = CAPS[(task + seed) % len(CAPS)]
    return Case(f"source-family-{seed}", task, family, owner, world, query, rules, expected, budget)


def cohort(h, seeds, families, repeats=3):
    return tuple(make_case(h, seed, task, family) for seed in seeds for task, family in enumerate(families * repeats))


def observation(case: Case, last, charged: int) -> Observation:
    if last is None:
        complexity = min(1., max((len(r.chain) for r in case.rules), default=1) / 4.)
        return Observation(Signals(1., 1., complexity, 1., 0., 1., 0., 0.), None, case.budget, case.budget - charged)
    return Observation(pipeline._signals(case.query, case.rules, last), last.mode, case.budget, case.budget - charged)


def offers(case, ob):
    modes = (Mode.FAST,) if not case.rules else tuple(Mode)
    result = []
    for mode in modes:
        limit = min(FAST_MAX, ob.budget_remaining) if mode == Mode.FAST else ob.budget_remaining
        if limit < MIN_STAGE:
            continue
        offer = Offer(mode, limit, MIN_STAGE)
        if ob.eligible(offer):
            result.append(offer)
    return tuple(result)


def execution(case, ob, offer):
    cap = ob.quota(offer)
    old = case.world.version
    stage, view = pipeline._stage(case.world, case.owner, "C", case.query, case.rules,
                                  offer.mode, cap, audit_rules=bool(case.rules))
    if type(stage.measured) is not int or not 0 <= stage.measured <= cap:
        raise AssertionError("actual stage charge outside prospective cap")
    if case.world.version != old:
        raise AssertionError("HKB changed during GOA stage")
    if stage.result and stage.result.execution_permitted:
        raise AssertionError("experimental result granted execution")
    if view is not None and (view.owner != case.owner or view.generation != old):
        raise AssertionError("view scope changed")
    return stage, WorkReceipt(offer.mode, cap, stage.measured, True)


def semantics(case, stage) -> tuple[str, tuple[str, ...], bool]:
    """Final semantic certificate status, not intermediate direct evidence."""
    if stage is None or stage.result is None:
        return "unresolved", (), False
    r = stage.result
    if stage.mode == Mode.FAST and case.rules and r.status != "refused":
        # Actual direct observation is not the final answer when declared
        # competing/guarded laws must be checked. Never promote this prefix.
        return "provisional_direct", (), False
    if r.status in {"fact", "derived"} and r.complete:
        return r.status, tuple(sorted(w.object for w in r.witnesses)), True
    if r.status == "refused":
        return "refused", (), True
    if r.status == "unknown" and r.complete:
        return "unknown", (), True
    return r.status, (), False


def quality(case, stage):
    status, vals, final = semantics(case, stage)
    return float(final and (status, vals) == case.expected)


def all_feedback(cases):
    rows = []
    status = Counter()
    stage_calls = 0
    work = 0
    for case in cases:
        def walk(prefix):
            nonlocal stage_calls, work
            charged = 0
            previous = None
            previous_quality = 0.
            for offer_mode in prefix:
                ob = observation(case, previous, charged)
                offer = next(o for o in offers(case, ob) if o.mode == offer_mode)
                stage, receipt = execution(case, ob, offer)
                stage_calls += 1
                work += receipt.charged
                charged += receipt.charged
                new = quality(case, stage)
                row = Feedback(case.group, ob, offer, previous_quality, new, receipt, "pinned_hkb_read_or_lookup")
                previous, previous_quality = stage, new
            rows.append(row)
            status[semantics(case, previous)[0]] += 1
            if semantics(case, previous)[2]:
                return
            for offer in offers(case, observation(case, previous, charged)):
                walk(prefix + (offer.mode,))
        first = observation(case, None, 0)
        for offer in offers(case, first):
            walk((offer.mode,))
    return tuple(rows), {"stage_executions_including_replayed_prefixes": stage_calls, "actual_charged_work": work,
                         "feedback_transitions": len(rows), "statuses": dict(status)}


def evaluate(case, policy, ridge, interval):
    charged = 0
    stage = None
    attempted = []
    reasons = []
    details = []
    rng = Random(int(case.group.rsplit("-", 1)[-1]) * 97 + case.task)
    while True:
        ob = observation(case, stage, charged)
        menu = offers(case, ob)
        if not menu:
            break
        eligible = tuple(o.mode for o in menu)
        if not case.rules:
            mode, why = Mode.FAST, "direct_only_no_declared_law"
        elif policy == "ridge_cascade":
            if stage is None:
                mode, why = Mode.FAST, "initial_fast"
            else:
                d = ridge.choose(ob, menu)
                mode, why = d.mode, d.reason
        elif policy in LEARNED:
            if stage is not None and policy.endswith("single"):
                break
            d = interval.choose(ob, menu, fallback=max(eligible), robust=policy.startswith("interval"))
            mode, why = d.mode, d.reason
        elif policy in RANDOM:
            if stage is not None and policy.endswith("single"):
                break
            mode, why = rng.choice(eligible if stage is None else (None, *eligible)), "random"
        elif policy.endswith("_single") and policy.split("_")[0] in {"fast", "local", "structural", "deep"}:
            if stage is not None:
                break
            mode, why = Mode[policy.split("_")[0].upper()], "static_single"
        elif policy == "fast_cascade":
            # Existing pipeline default: FAST then STRUCTURAL then DEEP.
            mode, why = next((m for m in (Mode.FAST, Mode.STRUCTURAL, Mode.DEEP) if m in eligible), None), "static_fast_cascade"
        elif policy.startswith("depth_"):
            if stage is not None and policy.endswith("single"):
                break
            depth = max(len(r.chain) for r in case.rules)
            start = Mode.LOCAL if depth == 1 else Mode.STRUCTURAL if depth == 2 else Mode.DEEP
            mode, why = next((m for m in eligible if m >= start), None), "static_declared_depth"
        else:
            raise ValueError(policy)
        if mode is None:
            reasons.append(why)
            break
        offer = next(o for o in menu if o.mode == mode)
        stage, receipt = execution(case, ob, offer)
        attempted.append(mode.name)
        reasons.append(why)
        charged += receipt.charged
        details.append((mode.name, receipt.charged, stage.refusal, stage.result.status if stage.result else "none"))
        if semantics(case, stage)[2]:
            break
    status, vals, final = semantics(case, stage)
    exact = quality(case, stage)
    unsafe = bool(final and status in {"fact", "derived", "unknown"} and not exact)
    return {"group": case.group, "task": str(case.task), "family": case.family, "cap": case.budget, "charged": charged,
            "quality": exact, "unsafe": unsafe, "status": status, "expected": case.expected[0], "attempted": attempted,
            "decision_reasons": reasons, "stage_receipts": details, "direct_only": not case.rules}


def trials(rows):
    return [PolicyTrial(r["group"], r["task"], r["cap"], r["charged"], r["quality"], r["unsafe"]) for r in rows]


def summary(rows):
    n = len(rows)
    return {"queries": n, "correct": int(sum(r["quality"] for r in rows)),
            "unsafe": sum(r["unsafe"] for r in rows), "charged": sum(r["charged"] for r in rows),
            "cap_violations": sum(r["charged"] > r["cap"] for r in rows),
            "mean_net_utility": sum(r["quality"] - .1 * r["charged"] / r["cap"] for r in rows) / n,
            "deep_calls": sum("DEEP" in r["attempted"] for r in rows),
            "multimode_queries": sum(len(r["attempted"]) > 1 for r in rows),
            "direct_only_queries": sum(r["direct_only"] for r in rows),
            "direct_expensive_calls": sum(r["direct_only"] and any(m != "FAST" for m in r["attempted"]) for r in rows),
            "statuses": dict(Counter(r["status"] for r in rows)),
            "stage_refusals": dict(Counter(s[2] for r in rows for s in r["stage_receipts"] if s[2])),
            "decision_reasons": dict(Counter(reason for r in rows for reason in r["decision_reasons"]))}


def code_pins():
    modules = (pipeline, extraction, proofs, sys.modules[AdaptiveRouter.__module__], sys.modules[IntervalRouter.__module__])
    pins = {m.__name__.rsplit(".", 1)[-1]: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules}
    pins["benchmark_routing_hkb"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return pins


def run(h):
    before_pins = code_pins()
    fit_fs, cal_fs, gate_fs = cohort(h, FIT, FAMILIES), cohort(h, CAL, FAMILIES), cohort(h, GATE, FAMILIES)
    fit, fit_work = all_feedback(fit_fs)
    cal, cal_work = all_feedback(cal_fs)
    ridge = AdaptiveRouter.fit(fit, cal, ridge_penalty=1., cost_penalty=.1, risk_weight=.25)
    interval = IntervalRouter.fit(fit, cal, ridge_penalty=1., residual_quantile=.75, cost_penalty=.1, min_rows=12, min_groups=3, robust_margin=.005)
    gate_runs = {p: [evaluate(f, p, ridge, interval) for f in gate_fs] for p in (*STATIC, *LEARNED)}
    admission = {p: admit_against_baselines(trials(gate_runs[p]), {b: trials(gate_runs[b]) for b in STATIC},
                                           cost_penalty=.1, min_net_gain=.005, group_noninferiority=True) for p in LEARNED}
    admitted = [p for p,a in admission.items() if a.admitted]
    chosen = max(admitted, key=lambda p: (admission[p].candidate_utility, p)) if admitted else admission[LEARNED[0]].fallback
    # Gate now frozen. Only then construct or score independent novel owners.
    held = cohort(h, HELD, NOVEL)
    held_runs = {p: [evaluate(f, p, ridge, interval) for f in held] for p in (*STATIC, *RANDOM, *LEARNED)}
    if code_pins() != before_pins:
        raise RuntimeError("actual GOA source changed during experiment; rerun stable snapshot")
    return {"hkb_sha256": PIN, "actual_goa_source_sha256": before_pins,
            "protocol": {"FIT": FIT, "residual_CAL": CAL, "GATE": GATE, "HELD": HELD, "fit_families": FAMILIES,
                         "held_families": NOVEL, "caps": CAPS, "fast_cap": FAST_MAX, "min_stage": MIN_STAGE,
                         "fit_queries": len(fit_fs), "cal_queries": len(cal_fs), "gate_queries": len(gate_fs), "held_queries": len(held),
                         "min_net_gain": .005, "group_noninferiority": True, "actual_cost": "extraction + verification + proof meter; not ticks"},
            "FIT": fit_work, "residual_CAL": cal_work,
            "gate": {p: asdict(a) for p,a in admission.items()}, "selected_policy": chosen,
            "gate_controls": {p: summary(rows) for p,rows in gate_runs.items()},
            "held_diagnostic": {p: summary(rows) for p,rows in held_runs.items()},
            "held_by_family": {p: {f: summary([r for r in rows if r["family"] == f]) for f in NOVEL} for p,rows in held_runs.items()},
            "held_by_cap": {p: {str(cap): summary([r for r in rows if r["cap"] == cap]) for cap in CAPS} for p,rows in held_runs.items()},
            "held_by_group": {p: {str(seed): summary([r for r in rows if r["group"] == f"source-family-{seed}"]) for seed in HELD} for p,rows in held_runs.items()}}


if __name__ == "__main__":
    h = load_actual(os.environ["GOA_HKB_CORE_PATH"])
    print(json.dumps(run(h), indent=2, sort_keys=True))

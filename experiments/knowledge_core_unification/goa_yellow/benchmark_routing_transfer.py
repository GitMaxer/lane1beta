"""Locked follow-on transfer protocol; initial pilot outputs unchanged.

FIT & residual calibration reuse pilot seeds; an extra disjoint gate cohort
chooses a safe static fallback before evaluating previously unseen graphs.
Novel topology families use no reward labels in input signals. Candidate held
numbers remain diagnostic if strict CAL admission refuses.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from random import Random

try:
    from .adaptive_routing import AdaptiveRouter, PolicyTrial, admit_against_baselines
    from .benchmark_routing import (BUDGETS, CAL_SEEDS, FIT_SEEDS, FAMILIES, POLICIES,
        Fact, Fixture, Query, evaluate, feedback_rows, fixtures, summarize)
except ImportError:
    from adaptive_routing import AdaptiveRouter, PolicyTrial, admit_against_baselines
    from benchmark_routing import (BUDGETS, CAL_SEEDS, FIT_SEEDS, FAMILIES, POLICIES,
        Fact, Fixture, Query, evaluate, feedback_rows, fixtures, summarize)

GATE_SEEDS = (42101, 42109, 42119, 42131)
TRANSFER_SEEDS = (43103, 43117, 43133, 43151)
NOVEL = ("wide_fanout", "long_chain", "cross_scope", "late_conflict", "reverse_noise", "layer_merge")
STATIC = ("fast", "local", "structural", "deep", "sequential", "rule")


def challenge(seed: int, task_id: int, family: str) -> Fixture:
    rng = Random(seed * 1_000_033 + task_id)
    depth = {
        "wide_fanout": rng.randint(2, 4), "long_chain": 6,
        "cross_scope": rng.randint(2, 5), "late_conflict": 5,
        "reverse_noise": rng.randint(3, 5), "layer_merge": rng.randint(3, 5),
    }[family]
    q = Query("entry", tuple(f"step_{i}" for i in range(depth)), "destination", "given", "scene", bool(task_id % 4))
    rows = []
    def add(a, role, b, source="given", context="scene", version=1, positive=True):
        rows.append(Fact(len(rows), a, role, b, source, context, version, positive))
    nodes = ["entry"] + [f"spine_{i}" for i in range(1, depth)] + ["destination"]
    for i, role in enumerate(q.roles):
        a,b = nodes[i:i+2]
        add(a, role, b)
        if family == "late_conflict" and i == depth - 1:
            add(a, role, b, positive=False)
        elif family == "cross_scope" and i == depth - 1:
            add(a, role, b, version=2, positive=False)
            add(a, role, b, source="stale_owner", version=50)
            add(a, role, b, context="other_scene", version=50)
        elif family == "reverse_noise":
            add(b, role, a)  # direction must not be erased
        width = rng.randint(6, 12) if family == "wide_fanout" else rng.randint(1, 3)
        for j in range(width):
            leaf = f"branch_{i}_{j}"
            add(a, role, leaf)
            if i + 1 < depth:
                dest = nodes[i+2] if family == "layer_merge" and j % 2 == 0 else f"culdesac_{i}_{j}"
                add(leaf, q.roles[i+1], dest)
    for j in range(50):
        add(f"distant_{j}", "noise", f"distant_{j+1}")
    rng.shuffle(rows)
    facts = tuple(Fact(i, f.left, f.role, f.right, f.source, f.context, f.version, f.positive) for i, f in enumerate(rows))
    return Fixture(f"family-seed-{seed}", task_id, family, facts, q, BUDGETS[(task_id + seed) % len(BUDGETS)])


def trials(rows):
    return [PolicyTrial(row["group"], str(row["task_id"]), row["cap"], row["work"], row["quality"], bool(row["unsafe"])) for row in rows]


def run_transfer():
    fit_rows, cal_rows = feedback_rows(fixtures(FIT_SEEDS)), feedback_rows(fixtures(CAL_SEEDS))
    router = AdaptiveRouter.fit(fit_rows, cal_rows, ridge_penalty=1., cost_penalty=.1, risk_weight=.25)
    gate_fs = fixtures(GATE_SEEDS)
    cal_runs = {policy: [evaluate(f, policy, router) for f in gate_fs] for policy in (*STATIC, "adaptive")}
    gate = admit_against_baselines(
        trials(cal_runs["adaptive"]),
        {policy: trials(cal_runs[policy]) for policy in STATIC},
        cost_penalty=.1, min_net_gain=.005, group_noninferiority=True,
    )
    selected = "adaptive" if gate.admitted else gate.fallback
    # Gate is fixed *before* held evaluation; no held-aware model repair.
    held = tuple(challenge(seed, i, family) for seed in TRANSFER_SEEDS for i, family in enumerate(NOVEL * 4))
    runs = {policy: [evaluate(f, policy, router) for f in held] for policy in POLICIES}
    return {
        "protocol": {"fit_seeds": FIT_SEEDS, "residual_cal_seeds": CAL_SEEDS,
                     "gate_seeds": GATE_SEEDS, "novel_held_seeds": TRANSFER_SEEDS,
                     "fit_families": FAMILIES, "novel_held_families": NOVEL,
                     "gate_queries": len(gate_fs), "held_queries": len(held),
                     "min_net_gain": .005, "group_noninferiority": True,
                     "cost_units": "bucket probes + edge inspections; index built once and excluded"},
        "gate": asdict(gate),
        "gate_controls": {p: summarize(rows) for p, rows in cal_runs.items()},
        "selected_policy": selected,
        "selected_held": summarize(runs[selected]) if selected else None,
        "held_diagnostic": {p: summarize(rows) for p, rows in runs.items()},
        "held_by_family": {p: {f: summarize([r for r in rows if r["family"] == f]) for f in NOVEL}
                           for p, rows in runs.items()},
        "held_by_cap": {p: {str(cap): summarize([r for r in rows if r["cap"] == cap]) for cap in BUDGETS}
                        for p, rows in runs.items()},
    }

if __name__ == "__main__":
    print(json.dumps(run_transfer(), indent=2, sort_keys=True))

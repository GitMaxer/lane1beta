"""Fixed-budget comparisons on independent worlds and disjoint final states."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .diagnosis import diagnose
from .learner import Explorer, review
from .model import TOLERANCE
from .observations import CONDITIONS, Reading, Receipt
from .stress import late
from .world import NATIVE, SEEDS, World

HELD = tuple(range(4701, 4713))
LIMITS = (64, 96, 128)
POLICIES = {
    "passive": {"policy": "passive"},
    "random": {"policy": "random"},
    "coverage": {"policy": "coverage"},
    "active": {},
    "hybrid": {"policy": "hybrid"},
    "reserve": {"policy": "hybrid"},
    "mispair": {"policy": "hybrid"},
    "pooled_contexts": {"split": False},
    "orthogonal": {"orthogonal": True},
    "copied_votes": {"mode": "copies"},
    "without_twin": {"mode": "treated"},
}


def score(w, explorer, decisions):
    rows = Counter()
    for _, reason, discord, skipped, _ in explorer.log:
        rows["acquisition"] += 1
        rows["disputes"] += int(discord)
        rows["quarantined"] += int(skipped)
        rows["retests"] += int(reason == "retest")
        rows["disagreements"] += int(reason == "disagreement")
    ids = w.test
    x = w.state[ids]
    stable = []
    for port, v in enumerate(decisions):
        name = w.names[port]
        model = v.proposal
        verified = v.status == "verified"
        rows["audit_pairs"] += 12 + v.retries
        rows["retries"] += v.retries
        rows["audit_skips"] += 12 - v.reviewed
        rows["status_" + v.status] += 1
        if name == "latent":
            rows["latent"] += 1
            rows["latent_proposed"] += int(model is not None)
            rows["latent_open"] += int(verified)
            rows["latent_reproduced"] += int(v.status == "conflict")
            continue
        stable.append(port)
        rows["laws"] += 1
        rows["verified"] += int(verified)
        rows["proposed"] += int(model is not None)
        if name in ("switch", "fork"):
            rows["gated"] += 1
            rows["correct_split"] += int(verified and model.gate == w.gates[port])
        else:
            rows["false_split"] += int(verified and model.gate is not None)
        rows["collisions"] += v.collisions if verified else 0
        for c in CONDITIONS:
            reference = w.state[w.step(port, ids, c)]
            rank = w.truth_rank(port, c)
            loss = rank < 4
            rows["loss_cases"] += int(loss)
            rows["invertible_cases"] += int(not loss)
            rows["queries"] += len(x)
            rows["loss_queries"] += len(x) * loss
            rows["null_queries"] += len(x) * (name == "idle")
            if model is None:
                continue
            law = model.law(c)
            y = law.apply(x)
            good = np.linalg.norm(y - reference, axis=1) <= TOLERANCE
            rows["before_audit"] += int(good.sum())
            rows["raw_issued"] += len(x)
            if not verified:
                continue
            # Batch equivalent of Verdict.predict's out-of-chart check.
            allow = (
                np.linalg.norm(law.chart.decode(law.chart.encode(x)) - x, axis=1)
                <= 0.12
            )
            hits = int((allow & good).sum())
            rows["issued"] += int(allow.sum())
            rows["correct"] += hits
            rows["loss_correct"] += hits * loss
            rows["null_correct"] += hits * (name == "idle")
            rows["rank_correct"] += int(law.rank == rank)
            rows["loss_detected"] += int(loss and law.rank < law.chart.dim)
            rows["false_loss"] += int(not loss and law.rank < law.chart.dim)
            inverse = v.predict(reference[0], c, inverse=True)
            rows["unsafe_inverse"] += int(loss and inverse is not None)
            rows["inverse_correct"] += int(
                not loss
                and inverse is not None
                and np.linalg.norm(inverse - x[0]) <= TOLERANCE
            )
    # Two actions, no re-observation of the intermediate state. Check both orders.
    for i in stable:
        for j in stable:
            for c in CONDITIONS:
                rows["chains"] += len(x)
                a, b = decisions[i], decisions[j]
                if a.status != "verified" or b.status != "verified":
                    continue
                first = a.proposal.law(c)
                second = b.proposal.law(c)
                mid = first.apply(x)
                y = second.apply(mid)
                target = w.state[w.step(j, w.step(i, ids, c), c)]
                allow = (
                    np.linalg.norm(
                        first.chart.decode(first.chart.encode(x)) - x, axis=1
                    )
                    <= 0.12
                )
                rows["chains_issued"] += int(allow.sum())
                rows["chains_correct"] += int(
                    (allow & (np.linalg.norm(target - y, axis=1) <= TOLERANCE)).sum()
                )
    return rows


def mispair(agent):
    """Roll controls only within port and lineage. Never consult test outcomes."""
    other = Explorer(agent.pool, agent.ports)
    windows = [[] for _ in range(agent.ports)]
    for r, *_ in agent.log:
        windows[r.request.port].append(r)
    for window in windows:
        for i, r in enumerate(window):
            controls = {x.lineage: x.omitted for x in window[i - 1].readings}
            faulty = tuple(
                Reading(x.lineage, x.treated, controls[x.lineage]) for x in r.readings
            )
            other.observe(Receipt(r.group, r.request, faulty))
    return other


def run_one(seed, kind, folder, name):
    w = World(seed, kind, folder)
    agent = Explorer(w.state[w.train], len(w.names), seed=seed + 319, **POLICIES[name])
    result = {}
    for limit in (
        LIMITS
        if name in ("active", "passive", "coverage", "random", "hybrid")
        else (96,)
    ):
        agent.run(w.sample, limit)
        if name == "mispair":
            agent = mispair(agent)
        spare = limit - len(agent.log) if name == "reserve" else 0
        # Separate, deterministic audit stream. No proposals can learn from it.
        validation = World(seed, kind, folder)
        decisions = review(agent, w.state[w.review], validation.sample, reserve=spare)
        stats = score(w, agent, decisions)
        if (
            len(validation.used) != stats["audit_pairs"]
            or stats["acquisition"] + stats["audit_pairs"] > limit + 96
        ):
            raise AssertionError("budget violation")
        result[str(limit)] = dict(stats)
    return result


def group(seeds, kind, folder, policies=POLICIES):
    rows = {}
    for seed in seeds:
        rows[str(seed)] = {k: run_one(seed, kind, folder, k) for k in policies}
    totals = {}
    for name in policies:
        totals[name] = {}
        for limit in rows[str(seeds[0])][name]:
            total = Counter()
            for row in rows.values():
                total.update(row[name][limit])
            totals[name][limit] = dict(total)
    fields = (
        "acquisition",
        "audit_pairs",
        "verified",
        "correct",
        "issued",
        "loss_detected",
        "latent_open",
        "correct_split",
        "chains_correct",
        "chains_issued",
    )
    compact = {
        seed: {policy: [r["96"].get(k, 0) for k in fields] for policy, r in v.items()}
        for seed, v in rows.items()
    }
    return {"fields": list(fields), "at_96": compact, "totals": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = {"synthetic": group(SEEDS, "synthetic", None)}
    output["held"] = group(
        HELD, "synthetic", None, ("random", "coverage", "active", "hybrid", "reserve")
    )
    output["diagnosis"] = diagnose(SEEDS)
    output["held_diagnosis"] = diagnose(HELD)
    output["late"] = late()
    if args.native:
        for kind in ("events", "pooled"):
            output[kind] = group(NATIVE, kind, args.native)
    if args.check:
        expected = json.loads(Path(__file__).with_name("results.json").read_text())
        if any(data != expected[k] for k, data in output.items()):
            raise SystemExit("causality replay differs")
        print("Exact replay:", ", ".join(output))
    else:
        print(json.dumps(output, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

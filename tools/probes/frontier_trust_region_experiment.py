"""Small deterministic nonlinear counterexample and incompatibility control.

This is synthetic algebra, not Flat, spiking, language, TDR or native quality
evidence. The independent held-out monitor is NEVER supplied to the gate.
Run: python -m tools.probes.frontier_trust_region_experiment
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace

import numpy as np

from tools.probes.frontier_dynamic_trust_region import (
    Anchor, OldRow, Panel, Policy, Readback, decide,
)

SEEDS = (7, 17, 29, 41, 71)
STEPS = 48
RADIUS = 0.12
TOLERANCE = 0.025
ARMS = ("stock", "scalar_guard", "static_guard", "dynamic_no_recenter", "dynamic")
POLICY = Policy(min_radius=0.0005, max_radius=RADIUS, max_trials=8,
                max_sweeps=256)


def _clip(d, radius):
    norm = np.linalg.norm(d)
    return d * min(1.0, radius / norm) if norm else d


def _panel(values, receipt):
    return Panel(tuple(OldRow(key, float(v), True) for key, v in zip(
        ("readout/a/0", "readout/b/0", "tdr_proxy/a/0"), values)), receipt)


def _model(seed):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    a, b, c = rng.uniform(0.35, 0.75, size=3)
    target = rng.uniform(0.9, 1.25, size=3)
    offset = rng.uniform(-0.2, 0.2, size=3)

    def old(w):
        x = q @ w
        return np.tanh(offset + [x[0] - a * x[1] ** 2,
                                 x[2] + b * x[1] * x[3],
                                 x[4] - c * np.sin(x[3]) * x[1]])

    def new_loss(w):
        residual = (q @ w)[[1, 3, 5]] - target
        return float(0.5 * (residual @ residual))

    def proposal(w):
        d = np.zeros(6)
        d[[1, 3, 5]] = target - (q @ w)[[1, 3, 5]]
        return 0.4 * (q.T @ d)

    def monitor(w):
        # A separate old relation absent from the training panel. Exposes
        # why even perfectly bounded measured rows do not imply generalization.
        x = q @ w
        return float(abs(np.tanh(x[1] + x[5])))

    return old, new_loss, proposal, monitor


def run_seed(seed):
    old, loss, proposal, monitor = _model(seed)
    start = np.zeros(6)
    ref = old(start)
    anchor = Anchor(_panel(ref, f"synthetic-{seed}-pre-B"), (TOLERANCE,) * 3)
    # Fixed pre-B nullspace. Same FD method/step as the dynamic arm.
    h = POLICY.fd_step
    e = np.eye(6) * h
    j0 = np.stack([(old(v) - old(-v)) / (2 * h) for v in e], axis=1)
    _, s, vh = np.linalg.svd(j0, full_matrices=True)
    rank = int(np.sum(s > s[0] * 1e-8))
    null = vh[rank:].T
    output = {}
    for arm in ARMS:
        policy = replace(POLICY, recenter=False) if arm == "dynamic_no_recenter" else POLICY
        w = start.copy()
        radius = RADIUS
        accepted = 0
        calls = 0
        statuses = {}
        peak_ratio = 0.0
        trace = []
        for tick in range(STEPS):
            d = _clip(proposal(w), radius if arm.startswith("dynamic") else RADIUS)
            if arm == "stock":
                step, status = d, "stock"
            elif arm in ("scalar_guard", "static_guard"):
                direction = d if arm == "scalar_guard" else null @ (null.T @ d)
                step = np.zeros_like(w)
                status = "no_admissible_progress"
                for k in range(POLICY.max_trials):
                    candidate = direction * 0.5 ** k
                    calls += 1
                    if (np.max(np.abs(old(w + candidate) - ref)) <= TOLERANCE
                            and loss(w) - loss(w + candidate) >= POLICY.min_gain):
                        step = candidate
                        status = "accepted"
                        break
            else:
                origin, credit = f"{seed}/B/{tick}", f"B/train/content/{tick}"

                def probe(delta):
                    z = w + delta
                    return Readback(_panel(old(z), origin), origin, credit,
                                    loss(z), True, True)

                decision = decide(anchor, d, probe=probe, origin=origin,
                                  new_receipt=credit, radius=radius, policy=policy)
                step = np.asarray(decision.update)
                status = decision.status
                calls += decision.readbacks
                radius = decision.next_radius
            statuses[status] = statuses.get(status, 0) + 1
            accepted += int(np.linalg.norm(step) > 0)
            w = w + step
            ratio = float(np.max(np.abs(old(w) - ref)) / TOLERANCE)
            peak_ratio = max(peak_ratio, ratio)
            trace.append({"step": tick + 1, "loss": loss(w),
                          "drift_ratio": ratio, "heldout_drift": monitor(w),
                          "write_norm": float(np.linalg.norm(step)),
                          "status": status, "next_radius": radius})
        output[arm] = {
            "initial_new_loss": loss(start), "final_new_loss": loss(w),
            "old_max_drift": float(np.max(np.abs(old(w) - ref))),
            "peak_old_drift_ratio": peak_ratio, "accepted_steps": accepted,
            "readbacks": calls, "heldout_monitor_drift": monitor(w),
            "statuses": statuses, "trace": trace,
        }
    return output


def incompatible_control():
    """No spare local direction: stable old and fully new are incompatible."""
    w = np.zeros(1)
    anchor = Anchor(Panel((OldRow("old/readout/train", 0.0, True),), "pre-B"),
                    (TOLERANCE,))
    radius = RADIUS
    statuses = {}
    peak = 0.0
    for tick in range(STEPS):
        origin = f"incompatible/{tick}"

        def probe(delta):
            x = float((w + delta)[0])
            return Readback(Panel((OldRow("old/readout/train", x, True),), origin),
                            origin, "B/train/content", 0.5 * (1 - x)**2,
                            True, True)

        d = _clip(0.4 * (1 - w), radius)
        dec = decide(anchor, d, probe=probe, origin=origin,
                     new_receipt="B/train/content", radius=radius, policy=POLICY)
        w += np.asarray(dec.update)
        radius = dec.next_radius
        statuses[dec.status] = statuses.get(dec.status, 0) + 1
        peak = max(peak, abs(float(w[0])))
    return {"final_new_loss": 0.5 * (1 - float(w[0]))**2,
            "peak_old_drift": peak, "reachable_target": False, "statuses": statuses}


def experiment():
    by_seed = {str(seed): run_seed(seed) for seed in SEEDS}
    summary = {}
    for arm in ARMS:
        rows = [v[arm] for v in by_seed.values()]
        summary[arm] = {
            "n": len(rows),
            "mean_final_new_loss": float(np.mean([r["final_new_loss"] for r in rows])),
            "mean_initial_new_loss": float(np.mean([r["initial_new_loss"] for r in rows])),
            "worst_peak_old_drift_ratio": max(r["peak_old_drift_ratio"] for r in rows),
            "old_budget_survival": sum(r["peak_old_drift_ratio"] <= 1 + 1e-12 for r in rows),
            "mean_heldout_monitor_drift": float(np.mean([r["heldout_monitor_drift"] for r in rows])),
            "total_readbacks": sum(r["readbacks"] for r in rows),
        }
    return {"kind": "synthetic_nonlinear_counterexample_not_native",
            "numpy": np.__version__, "seeds": SEEDS, "steps_per_arm": STEPS,
            "radius_cap": RADIUS, "old_tolerance_per_row": TOLERANCE,
            "policy": asdict(POLICY), "summary": summary,
            "incompatible_control": incompatible_control(), "by_seed": by_seed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true", help="omit per-step traces")
    args = parser.parse_args()
    result = experiment()
    if args.summary:
        for arms in result["by_seed"].values():
            for row in arms.values():
                del row["trace"]
    print(json.dumps(result, indent=2, allow_nan=False))

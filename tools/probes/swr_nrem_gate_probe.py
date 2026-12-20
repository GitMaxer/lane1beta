#!/usr/bin/env python3
"""Trace the existing SWR gates through early NREM on one v20 checkpoint.

This is a focused diagnostic, not a sweep. By default the production callback
is disabled and the probe only measures gate overlap. `--run-swr` exercises one
gated NREM replay attempt on the disposable in-memory organism.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import torch

from ziwago_assistant import ZiwagoBiologicalSNNAssistant


SWR_ADENOSINE_THRESHOLD = 0.55
SWR_ACH_MAX = 0.40


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=250,
                        help="Number of 1 ms NREM ticks to observe (default: 250).")
    parser.add_argument("--start-pressure", type=float, default=0.61,
                        help="Initial global process_s / s.ado at NREM entry.")
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--run-swr", action="store_true",
                        help="Allow the production NREM callback to perform one gated replay.")
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        parser.error("checkpoint must exist")
    if args.steps < 1 or not 0.55 < args.start_pressure <= 1.0:
        parser.error("steps must be positive and start-pressure must be in (0.55, 1.0]")

    torch.set_num_threads(4)
    started = time.perf_counter()
    checkpoint_hash = sha256_file(checkpoint)
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=checkpoint, workers=1, cpu_threads=4,
        seed=args.seed, expected_checkpoint_sha256=checkpoint_hash,
        runtime_version=20)
    runtime, core = assistant.genesis, assistant.organism
    life = core.life
    chemistry = core.chemistry
    initial = {
        "phase": chemistry.phase,
        "process_s": float(chemistry.process_s),
        "s_ado": float(chemistry.s.ado),
        "ach": float(chemistry.s.ach),
        "attention": float(life.previous_attention),
        "zone_ado_mean": float(chemistry.zone_ado.mean()),
        "zone_ado_max": float(chemistry.zone_ado.max()),
    }

    # The object is discarded after the probe. The default path is read-only;
    # --run-swr intentionally permits one replay update to in-memory weights.
    if not args.run_swr:
        core.learning_enabled = False
        core.external_sleep_phase_fn = None
    chemistry.process_s = float(args.start_pressure)
    chemistry.request_sleep()
    if args.run_swr:
        runtime._on_sleep_phase("awake", "nrem")
        runtime._on_sleep_phase("nrem", "nrem")

    trace = []

    def sample(ms: int) -> dict:
        process_s = float(chemistry.process_s)
        global_ado = float(chemistry.s.ado)
        ach = float(chemistry.s.ach)
        zone_mean = float(chemistry.zone_ado.mean())
        zone_max = float(chemistry.zone_ado.max())
        return {
            "elapsed_nrem_ms": ms,
            "phase": chemistry.phase,
            "process_s": process_s,
            "global_ado": global_ado,
            "global_ado_is_process_s": global_ado == process_s,
            "zone_ado_mean": zone_mean,
            "zone_ado_max": zone_max,
            "ach": ach,
            "adenosine_gate_open": global_ado >= SWR_ADENOSINE_THRESHOLD,
            "ach_gate_open": ach <= SWR_ACH_MAX,
            "swr_gates_overlap": (global_ado >= SWR_ADENOSINE_THRESHOLD
                                  and ach <= SWR_ACH_MAX),
        }

    trace.append(sample(0))
    for elapsed in range(1, args.steps + 1):
        life.tick(core, torch.zeros(core.moe_cortex.n_in))
        trace.append(sample(elapsed))
        if chemistry.phase != "nrem":
            break

    ado_values = [row["global_ado"] for row in trace]
    zone_values = [row["zone_ado_mean"] for row in trace]
    ach_values = [row["ach"] for row in trace]
    joint = [row["elapsed_nrem_ms"] for row in trace if row["swr_gates_overlap"]]
    result = {
        "schema": "ziwago.swr_nrem_gate_probe.v1",
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "initial_state_before_pressure_setup": initial,
        "nrem_start_mode": "forced_at_natural_sleep_pressure_threshold",
        "nrem_start_process_s": float(args.start_pressure),
        "adenosine_source": "OrganismPhysiology.s.ado alias of process_s",
        "separate_local_signal": "OrganismPhysiology.zone_ado",
        "swr_adenosine_threshold": SWR_ADENOSINE_THRESHOLD,
        "swr_ach_max": SWR_ACH_MAX,
        "ticks_requested": int(args.steps),
        "ticks_observed": len(trace) - 1,
        "final_phase": chemistry.phase,
        "global_ado_min_max": [min(ado_values), max(ado_values)],
        "zone_ado_mean_min_max": [min(zone_values), max(zone_values)],
        "ach_min_max": [min(ach_values), max(ach_values)],
        "adenosine_gate_ticks": sum(row["adenosine_gate_open"] for row in trace),
        "ach_gate_ticks": sum(row["ach_gate_open"] for row in trace),
        "joint_gate_ticks": len(joint),
        "first_joint_gate_ms": joint[0] if joint else None,
        "last_joint_gate_ms": joint[-1] if joint else None,
        "trace": trace,
        "replay_performed": bool(args.run_swr and life.sleep_report.get(
            "hippocampus_swr_gate", {}).get("swr_attempted", False)),
        "apical_feedback_enabled": bool(getattr(core, "apical_feedback_enabled", False)),
        "sleep_report": life.sleep_report if args.run_swr else None,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    output = args.report or (ROOT / "runs" / "swr_nrem_gate_probe"
                             / f"swr_nrem_gate_{time.time_ns()}.json")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "trace"},
                     ensure_ascii=False, indent=2))
    print(f"report_path={output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

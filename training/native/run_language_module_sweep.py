#!/usr/bin/env python3
"""Train isolated language modules and a joint model from one common baseline.

Each condition gets its own output/checkpoint directory and is initialized from
the same seed/checkpoint. Chemistry remains dynamic, but its actuators can be
neutralized for the optional joint control arm; it is not treated as a
knowledge-bearing language module; `chemistry_policy` is a trainable relative
pathway modulator with no language-content storage.
"""
from __future__ import annotations

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))

import argparse
import gc
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_ziwago_v19 import ROOT, run_training


MODULES = (
    ("dendritic", "dendritic"),
    ("spiking", "spiking"),
    ("pc", "pc"),
    ("ba44", "ba44"),
    ("onset", "onset"),
    ("hippocampus", "hippocampus"),
    ("chemistry_policy", "chemistry_policy"),
    ("joint", "joint"),
)


def run_sweep(dataset: Path, acceptance: Path, output_root: Path,
              checkpoint: Path | None = None, *, epochs: int = 1,
              seed: int = 42, runtime_version: int = 20,
              workers: int = 4, cpu_threads: int = 8,
              conditions: tuple[str, ...] | None = None,
              include_chemistry_control: bool = False) -> dict:
    output_root = Path(output_root)
    produce_root = (ROOT / "Produce").resolve()
    resolved_output = output_root.resolve()
    if resolved_output == produce_root or produce_root in resolved_output.parents:
        raise ValueError("Sweep output must be outside the read-only Produce junction.")
    output_root.mkdir(parents=True, exist_ok=True)
    arms = [(name, scope, True) for name, scope in MODULES]
    if include_chemistry_control or (conditions and "joint_chemistry_off" in conditions):
        arms.append(("joint_chemistry_off", "joint", False))
    selected = set(name for name, _, _ in arms) if conditions is None else set(conditions)
    known = {name for name, _, _ in arms}
    unknown = selected - known
    if unknown:
        raise ValueError(f"Unknown sweep condition(s): {sorted(unknown)}")
    if not selected:
        raise ValueError("At least one sweep condition is required.")

    results = []
    for name, scope, chemistry_on in arms:
        if name not in selected:
            continue
        variant_dir = output_root / name
        (variant_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        try:
            result = run_training(
                dataset=dataset,
                acceptance=acceptance,
                output_dir=variant_dir,
                checkpoint=checkpoint,
                epochs=epochs,
                seed=seed,
                workers=workers,
                cpu_threads=cpu_threads,
                promote=False,
                runtime_version=runtime_version,
                training_modules=scope,
                chemistry_actuation_enabled=chemistry_on,
                evaluation_chemistry_actuation_enabled=True,
            )
            results.append({
                "condition": name,
                "training_modules": result.get("training_modules", []),
                "chemistry_training_actuation_enabled": chemistry_on,
                "chemistry_evaluation_actuation_enabled": True,
                "candidate": result.get("candidate"),
                "report_path": result.get("report_path"),
                "progress_path": result.get("progress_path"),
                "learning_counts": result.get("learning_counts", {}),
                "language_diagnostics": result.get("language_diagnostics", {}),
                "acceptance": result.get("acceptance", {}),
                "acceptance_scope": "assistant_acceptance_including_grounding_authority",
                "elapsed_seconds": round(time.perf_counter() - started, 2),
                "status": "completed",
            })
        except SystemExit as exc:
            results.append({
                "condition": name,
                "training_modules": scope,
                "chemistry_training_actuation_enabled": chemistry_on,
                "chemistry_evaluation_actuation_enabled": True,
                "elapsed_seconds": round(time.perf_counter() - started, 2),
                "status": "acceptance_failed",
                "exit_code": exc.code,
            })
        except Exception as exc:  # noqa: BLE001 - keep other independent arms running
            results.append({
                "condition": name,
                "training_modules": scope,
                "chemistry_training_actuation_enabled": chemistry_on,
                "chemistry_evaluation_actuation_enabled": True,
                "elapsed_seconds": round(time.perf_counter() - started, 2),
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
        finally:
            gc.collect()

    report = {
        "schema": "ziwago.language_module_sweep.v1",
        "runtime_version": runtime_version,
        "dataset": str(Path(dataset).resolve()),
        "acceptance": str(Path(acceptance).resolve()),
        "source_checkpoint": str(Path(checkpoint).resolve()) if checkpoint else None,
        "common_seed": seed,
        "epochs": epochs,
                "chemistry_role": "learned_relative_pathway_modulator_not_language_content",
        "conditions": results,
    }
    report_path = output_root / f"module_sweep_{time.time_ns()}.json"
    report["report_path"] = str(report_path.resolve())
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--acceptance", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True,
                        help="Writable workspace directory; each arm writes into a subdirectory.")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runtime-version", type=int, choices=(19, 20), default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--conditions", default="all",
                        help="all or comma-separated from: dendritic,spiking,pc,ba44,onset,hippocampus,chemistry_policy,joint,joint_chemistry_off")
    parser.add_argument("--include-chemistry-control", action="store_true",
                        help="add a joint-training arm with transmitter actuation neutralized")
    args = parser.parse_args()
    conditions = None if args.conditions.strip().lower() == "all" else tuple(
        part.strip().lower() for part in args.conditions.split(",") if part.strip())
    report = run_sweep(
        dataset=args.dataset,
        acceptance=args.acceptance,
        output_root=args.output_root,
        checkpoint=args.checkpoint,
        epochs=args.epochs,
        seed=args.seed,
        runtime_version=args.runtime_version,
        workers=args.workers,
        cpu_threads=args.cpu_threads,
        conditions=conditions,
        include_chemistry_control=args.include_chemistry_control,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Cache-only v2 experiments. Workloads require a capped Windows limited_run job.

Default: full only, seeds 1/2/3, teacher forcing, noise0.  --matrix explicitly
requests the expensive crossed section17 matrix.  No downloads or annotation.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
from importlib import metadata
from itertools import product
import json
import os
from pathlib import Path, PureWindowsPath
import platform
import subprocess
import sys
from time import perf_counter
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ziwago.v2_spec.config import Config, asset_hashes
from ziwago.v2_spec.experiments import (
    CONDITIONS, FRONTIER_CONDITIONS, MODES, NOISES, SEEDS, LABELS, UnsupportedCondition,
    acceptance_report, compact_evaluation, condition_config, construction_fixtures,
    fingerprint, implicit_closure_probe, make_model, manual_fixture_traces, summarize,
)

DEFAULT_CACHE = Path("D:/Ziwago18-storage/v1_spec/annotated_ud2000.json")


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def nonnegative_int(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return result


def probability(value):
    result = float(value)
    if not 0 <= result <= 1:
        raise argparse.ArgumentTypeError("must be a finite probability in [0,1]")
    return result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    for split in ("train", "dev", "test"):
        parser.add_argument(f"--{split}-count", type=positive_int, help="Default: all pinned cached rows")
    parser.add_argument("--seeds", nargs="+", type=nonnegative_int, default=list(SEEDS))
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["full"])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["teacher_forcing"])
    parser.add_argument("--noise-levels", nargs="+", type=probability, default=[0.0])
    parser.add_argument("--index-backend", choices=("exact", "ivfpq"), default="ivfpq")
    parser.add_argument("--automata", nargs="+", choices=("manual", "trained"), default=["trained"])
    parser.add_argument("--oracle-concept", action="store_true")
    parser.add_argument("--punctuation-boundary", action="store_true",
                        help="Use oracle_boundary=False; actual core boundary semantics are reported")
    parser.add_argument("--matrix", action="store_true", help="All conditions, modes, automata, concept/boundary regimes and five noise levels")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file, existing parent on D:")
    parser.add_argument("--save-model", type=Path, help="One full-model checkpoint; requires one seed/automaton/condition")
    parser.add_argument("--prompt", help="Generate after fitting, or from --checkpoint; never reparsed by Stanza")
    parser.add_argument("--checkpoint", type=Path, help="Generation only, no corpus fitting or acceptance claim")
    parser.add_argument("--max-steps", type=positive_int, default=128)
    parser.add_argument("--epochs", type=positive_int, default=3)
    parser.add_argument("--scheduled-sampling-rate", type=probability, default=0.0,
                        help="Opt-in replacement rate for model-predicted train inputs after one warmup epoch")
    parser.add_argument("--k-mem", type=positive_int, default=32)
    parser.add_argument("--shortlist", type=positive_int, default=64)
    parser.add_argument("--trace-limit", type=nonnegative_int, default=5,
                        help="Representative documents retained per evaluation; no giant prediction arrays")
    parser.add_argument("--ram-pct", type=positive_int, default=55)
    parser.add_argument("--cpu-pct", type=positive_int, default=50)
    parser.add_argument("--limited-child", action="store_true", help=argparse.SUPPRESS)
    return parser


def validate_arguments(args, parser, check_paths=True):
    """Pure budget/condition validation precedes all writes and all model allocation."""
    for name in ("seeds", "conditions", "modes", "noise_levels", "automata"):
        values = getattr(args, name)
        if not values or len(values) != len(set(values)):
            parser.error(f"--{name.replace('_', '-')} must contain distinct entries")
    if args.shortlist < args.k_mem:
        parser.error("--shortlist must be >= --k-mem")
    if args.scheduled_sampling_rate and (args.matrix or args.conditions != ["full"]
                                         or args.automata != ["trained"] or args.epochs < 2):
        parser.error("scheduled sampling requires full condition, trained automaton, >=2 epochs, and no --matrix")
    if not 5 <= args.ram_pct <= 55 or not 1 <= args.cpu_pct <= 50:
        parser.error("This runner permits RAM5..55% and CPU1..50% only")
    if args.matrix:
        args.conditions, args.modes = list(CONDITIONS), list(MODES)
        args.noise_levels, args.automata = list(NOISES), ["manual", "trained"]
        args.concept_regimes, args.boundary_regimes = [False, True], [False, True]
    else:
        args.concept_regimes, args.boundary_regimes = [args.oracle_concept], [not args.punctuation_boundary]
    if args.save_model and (args.conditions != ["full"] or len(args.seeds) != 1 or len(args.automata) != 1
                            or args.checkpoint):
        parser.error("--save-model requires full only, one seed, one automaton, no --checkpoint")
    if args.prompt is not None and not args.checkpoint and (
            len(args.conditions) != 1 or len(args.seeds) != 1 or len(args.automata) != 1):
        parser.error("--prompt after fitting requires exactly one condition, seed and automaton")
    if args.prompt is not None and not args.checkpoint and args.conditions[0] in {"B4", "B6"}:
        parser.error("Current v1 baseline API has no prompt-generation contract; use evaluation modes")
    if args.checkpoint and (args.matrix or args.save_model or args.conditions != ["full"]):
        parser.error("--checkpoint is generation-only, incompatible with matrix/baselines/save-model")
    if args.checkpoint and args.prompt is None:
        args.prompt = ""
    # Validate Config invariants before opening any output.
    try:
        base_config(args)
    except ValueError as error:
        parser.error(str(error))
    if check_paths:
        reads = [args.cache] + ([args.checkpoint] if args.checkpoint else [])
        outputs = [args.output, args.output.with_suffix(".run.log")]
        if args.save_model:
            outputs.append(args.save_model)
        outputs.extend(planned_stack_label_paths(args).values())
        for path in outputs:
            windows = PureWindowsPath(str(path))
            if windows.drive.lower() != "d:" or not windows.is_absolute():
                parser.error(f"All artifacts must use an absolute D: path: {path}")
            if not path.parent.is_dir():
                parser.error(f"Output parent must already exist: {path.parent}")
            existing_limiter_log = (args.limited_child and path == args.output.with_suffix(".run.log")
                                    and in_capped_job())
            if path.exists() and not existing_limiter_log:
                parser.error(f"Refusing to overwrite an existing artifact: {path}")
        if args.output.suffix.lower() != ".json":
            parser.error("--output must have .json extension")
        paths = [os.path.normcase(str(p.resolve())) for p in [*reads, *outputs]]
        if len(set(paths)) != len(paths):
            parser.error("Read-only inputs and all output artifacts must be distinct")
        required_reads = [args.checkpoint] if args.checkpoint else [args.cache]
        for path in required_reads:
            if not path.is_file():
                parser.error(f"Read-only input is missing: {path}")
        protected_roots = [ROOT / "data", ROOT / "ziwago", ROOT / "docs",
                           ROOT.with_name("Ziwago18original")]
        for output in outputs:
            for protected in protected_roots:
                if output.resolve().is_relative_to(protected.resolve()):
                    parser.error(f"Protected read-only path: {output}")
    return args


def parse_args(argv=None, check_paths=True):
    parser = build_parser()
    return validate_arguments(parser.parse_args(argv), parser, check_paths)


def base_config(args):
    return replace(Config.load(), index_backend=args.index_backend, max_steps=args.max_steps,
                   epochs=args.epochs, k_mem=args.k_mem, shortlist=args.shortlist,
                   scheduled_sampling_rate=args.scheduled_sampling_rate)


def planned_cells(args):
    if args.checkpoint:
        return []
    return [{"condition": condition, "seed": seed, "automaton": automaton,
             "mode": mode, "p_noise": noise, "oracle_concept": concept,
             "oracle_boundary": boundary}
            for condition, seed, automaton, mode, noise, concept, boundary in product(
                args.conditions, args.seeds, args.automata, args.modes, args.noise_levels,
                args.concept_regimes, args.boundary_regimes)]


def planned_stack_label_paths(args):
    """One exclusive CSV per fitted Frontier group, never per evaluation cell/load."""
    if args.checkpoint:
        return {}
    return {(condition, seed, automaton): args.output.with_name(
                f"{args.output.stem}.{condition}.seed{seed}.{automaton}.stack_labels.csv")
            for condition, seed, automaton in product(args.conditions, args.seeds, args.automata)
            if condition in FRONTIER_CONDITIONS}


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    # NumPy imports here are already required by the isolated vector controls.
    import numpy as np
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def atomic_json(path, report):
    """Validate nonfinite values first; unique sibling temp then atomic replace."""
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True,
                         separators=(",", ":"), default=json_default)
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def source_report():
    sources = [Path(__file__), ROOT / "docs/Ziwagov2_text.md",
               *sorted((ROOT / "ziwago/v2_spec").glob("*.py")),
               *sorted((ROOT / "ziwago/v1_spec").glob("*.py")),
               *sorted((ROOT / "ziwago/v1_spec/assets").glob("*.csv")),
               *sorted((ROOT / "ziwago/v1_spec/assets").glob("*.yaml")),
               ROOT / "scripts/run_v1_spec_baseline.py", ROOT / "tools/limited_run.py"]
    versions = {}
    for name in ("numpy", "PyYAML", "torch", "stanza"):
        try:
            versions[name] = metadata.version(name)  # metadata only, never import Stanza
        except metadata.PackageNotFoundError:
            versions[name] = "not_installed"
    return {"source_sha256": {str(p): file_digest(p) for p in sources},
            "assets_sha256": asset_hashes(), "versions": versions,
            "python": sys.version, "platform": platform.platform(),
            "machine": platform.machine(), "cpu_count": os.cpu_count()}


def in_capped_job():
    """A CLI marker alone is not permission to bypass the resource limiter."""
    if os.name != "nt":
        return False
    import ctypes
    from tools.limited_run import (JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
                                   JOBOBJECT_CPU_RATE_CONTROL_INFORMATION,
                                   JOB_OBJECT_LIMIT_JOB_MEMORY, CPU_RATE_CONTROL_ENABLE_HARD_CAP,
                                   total_physical_memory)
    kernel = ctypes.windll.kernel32
    query = kernel.QueryInformationJobObject
    query.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    query.restype = ctypes.c_int
    memory = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    cpu = JOBOBJECT_CPU_RATE_CONTROL_INFORMATION()
    if not query(None, 9, ctypes.byref(memory), ctypes.sizeof(memory), None):
        return False
    if not query(None, 15, ctypes.byref(cpu), ctypes.sizeof(cpu), None):
        return False
    return bool(memory.BasicLimitInformation.LimitFlags & JOB_OBJECT_LIMIT_JOB_MEMORY
                and 0 < memory.JobMemoryLimit <= int(total_physical_memory()[0] * .55)
                and cpu.ControlFlags & CPU_RATE_CONTROL_ENABLE_HARD_CAP == CPU_RATE_CONTROL_ENABLE_HARD_CAP
                and cpu.RateControl.CpuRate <= 5000)


def _coverage(report, plan):
    fields = ("condition", "seed", "automaton", "mode", "p_noise", "oracle_concept", "oracle_boundary")
    completed = {tuple(r.get(k) for k in fields) for r in report["records"]
                 if r.get("dataset") == "cached_test" and r.get("status") == "complete"}
    unsupported = {tuple(r.get(k) for k in fields) for r in report["records"]
                   if r.get("dataset") == "cached_test" and r.get("status") == "unsupported"}
    planned = {tuple(r[k] for k in fields) for r in plan}
    return {"planned_cached_test_cells": len(planned), "evaluated_cached_test_cells": len(completed),
            "unsupported_cached_test_cells": len(unsupported),
            "unevaluated_cells": [dict(zip(fields, key)) for key in sorted(planned - completed)],
            "matrix_requested": report["arguments"]["matrix"],
            "fixture_evaluations": sum(r.get("dataset") == "manual_fixtures" and r.get("status") == "complete"
                                       for r in report["records"]),
            "all_requested_cells_evaluated": completed == planned,
            "acceptance_matrix_complete": False}


def _implicit_probe_row(model, probe, group, mode):
    """Measure the no-comma POP target in teacher-forced and free-running modes."""
    oracle_boundary = mode == "teacher_forcing"
    started = perf_counter()
    result = model.evaluate([probe["document"]], mode=mode, oracle_concept=False,
                            oracle_boundary=oracle_boundary, p_noise=0.0, trace_limit=1)
    compact = compact_evaluation(result, trace_limit=1)
    trace = result.get("traces", [{}])[0]
    if isinstance(trace, dict):
        trace = trace.get("steps", [])
    elif isinstance(trace, list) and trace and isinstance(trace[0], dict) and "steps" in trace[0]:
        trace = trace[0]["steps"]
    if not isinstance(trace, list):
        trace = []
    predicted_pops = [row["position"] for row in trace if row.get("action") == "POP"]
    predicted_pushes = [row["position"] for row in trace if row.get("action") == "PUSH"]
    target_positions = [position for position, _ in probe["target_closures"]]
    target_position = target_positions[0]
    target_trace = next((row for row in trace if row.get("position") == target_position), {})
    target_depth = target_trace.get("depth")
    target_action = target_trace.get("action")
    gold_surface = probe["document"][target_position].text
    # TF consumes the gold surface at each position. Free-run consumes the
    # generated surface; a POP on an unrelated generated word is not an I1 hit.
    target_surface = (gold_surface if mode == "teacher_forcing" else
                      (target_trace.get("prediction") or [None])[0])
    surface_aligned = target_surface == gold_surface
    pop_opportunity = target_depth is not None and int(target_depth) > 0
    return {**group, "dataset": "implicit_closure_probe", "construction": probe["name"],
            "status": "complete", "acceptance_eligible": False,
            "evaluation_mode": mode, "oracle_boundary": oracle_boundary,
            "target_closures": [list(value) for value in probe["target_closures"]],
            "predicted_push_positions": predicted_pushes,
            "predicted_pop_positions": predicted_pops,
            "predicted_implicit_pop_positions": [position for position in predicted_pops
                if position in target_positions and not probe["commas_before_closure"]],
            "target_stack_depth": target_depth,
            "target_pop_opportunity": pop_opportunity,
            "gold_target_surface": gold_surface,
            "transition_surface": target_surface,
            "target_surface_aligned": surface_aligned,
            "target_action": target_action,
            "target_pop_hit": bool(target_action == "POP" and pop_opportunity and surface_aligned),
            "implicit_pop_counter": result.get("counters", {}).get("implicit_pop", 0),
            "evaluation": compact,
            "evaluation_wall_seconds": perf_counter() - started}


def execute(args):
    """Called only inside the capped job; callable controls themselves are import-safe."""
    if not in_capped_job():
        raise RuntimeError("Actual capped Windows Job Object required; use main/limited_run")
    if any(name == "stanza" or name.startswith("stanza.") for name in sys.modules):
        raise RuntimeError("Stanza must not be resident; reuse the frozen annotation cache")
    started, plan = perf_counter(), planned_cells(args)
    stack_label_paths = planned_stack_label_paths(args)
    report = {"schema": "ziwago-v2-section17.1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "arguments": vars(args).copy(),
              "config": base_config(args).report(), "sources": source_report(),
              "records": [], "training": [], "validation": [], "implicit_closure_probe_results": [], "plan": plan,
              "acceptance": {"status": "not_evaluated"},
              "labels": LABELS, "execution": {"launcher": "tools/limited_run.py", "capped_job_verified": True,
                  "ram_pct_requested": args.ram_pct, "cpu_pct_requested": args.cpu_pct,
                  "resource_measurements": "outer limited_run log, not measured by this report",
                  "corpus_access": "read only; pinned cached token fields; no Stanza/reparse/download"},
              "deviations": ["Local C1-C10 fixtures are not an independent acceptance corpus",
                  "B3 has no external LM partner; B5 is a local adjacent-record control, not an exact paper replica",
                  "B4/B6 retain v1 native vocabulary/training/budget; unsupported regimes have no scores",
                  "Comparisons pair the same selected train/dev/test documents and seeds, not external published numbers",
                  "Architecture-specific noise draw schedules are not claimed identical perturbation masks",
                  "Boundary=False uses predicted-token HARD punctuation/synthetic BOUNDARY, or comma after the previous predicted STOP lemma; not boundary-head votes or gold punctuation",
                  "Corpus evaluation is a selected cached subset; source provenance/counts are reported"]}
    atomic_json(args.output, report)
    try:
        if args.checkpoint:
            from ziwago.v2_spec.model import FrontierModel
            tick = perf_counter()
            model = FrontierModel.load(args.checkpoint)
            report["checkpoint"] = {"path": str(args.checkpoint), "sha256": file_digest(args.checkpoint),
                                    "load_seconds": perf_counter() - tick,
                                    "config": model.config.report(), "fingerprint": model.fingerprint()}
            report["generation"] = model.generate(args.prompt, max_steps=args.max_steps)
        else:
            from ziwago.v2_spec.data import load_cached_corpus
            tick = perf_counter()
            documents, report["corpus"] = load_cached_corpus(args.cache, args.train_count, args.dev_count, args.test_count)
            report["corpus_load_seconds"] = perf_counter() - tick
            report["counts"] = {split: {"documents": len(docs), "tokens_excluding_EOS": sum(map(len, docs)),
                                         "tokens_including_EOS": sum(len(d) + 1 for d in docs)}
                                for split, docs in documents.items()}
            comparison_id = fingerprint({"corpus": report["corpus"], "counts": report["counts"],
                                         "seeds": args.seeds, "base_config": asdict(base_config(args))})
            report["manual_preflight"] = manual_fixture_traces(args.seeds[0])
            fixtures = construction_fixtures()
            report["fixture_manifest"] = {name: fixture.report() for name, fixture in fixtures.items()}
            probe = implicit_closure_probe()
            report["implicit_closure_benchmark"] = {
                "name": probe["name"],
                "tokens": [asdict(token) for token in probe["document"]],
                "target_closures": [list(value) for value in probe["target_closures"]],
                "gold_actions": list(probe["gold_actions"]),
                "gold_action_report": probe["action_report"],
                "commas_before_closure": list(probe["commas_before_closure"]),
                "acceptance_eligible": False,
                "scope": "separate diagnostic; no comma before the relative-clause POP target",
            }
            atomic_json(args.output, report)
            if not report["manual_preflight"]["basic_transitions_pass"]:
                raise RuntimeError("C1/C2 manual transitions failed; trained branches blocked")
            for seed, automaton, condition in product(args.seeds, args.automata, args.conditions):
                config = replace(base_config(args), seed=seed, automaton=automaton)
                tick, model, unsupported = perf_counter(), None, None
                try:
                    model = make_model(condition, config)
                    training = model.fit(documents["train"])  # report, NOT a fluent model return
                    if training.get("status") == "unsupported":
                        raise UnsupportedCondition(training["reason"])
                except UnsupportedCondition as error:
                    unsupported, training = str(error), {"status": "unsupported", "reason": str(error)}
                group = {"condition": condition, "seed": seed, "automaton": automaton}
                csv_path = stack_label_paths.get((condition, seed, automaton))
                exporter = getattr(model, "export_stack_labels", None)
                if not unsupported and csv_path is not None and callable(exporter):
                    # The model owns the exclusive write; surface-only test doubles
                    # have no stack-label export contract. Do not mutate its fit report.
                    training = {**training, "stack_labels_csv": exporter(csv_path)}
                report["training"].append({**group, "report": training, "seconds": perf_counter() - tick,
                                           "condition_parameters": asdict(condition_config(condition, config)),
                                           "native_control_parameters": condition in {"B2", "B4", "B5", "B6"}})
                if not unsupported:
                    tick = perf_counter()
                    index = model.validate(documents["dev"])
                    report["validation"].append({**group, "index": index, "seconds": perf_counter() - tick})
                    frozen = model.fingerprint()
                    # Always retain the teacher-forced structure diagnostic;
                    # pair it with truly free-running inference without gold boundaries.
                    for probe_mode in ("teacher_forcing", "autonomous"):
                        row = _implicit_probe_row(model, probe, group, probe_mode)
                        report["implicit_closure_probe_results"].append(row)
                        report["elapsed_seconds"] = perf_counter() - started
                        atomic_json(args.output, report)
                group_cells = [cell for cell in plan if all(cell[k] == group[k] for k in group)]
                for cell in group_cells:
                    kwargs = {k: cell[k] for k in ("mode", "oracle_concept", "oracle_boundary", "p_noise")}
                    for construction, dataset, docs in [(None, "cached_test", documents["test"]),
                            *((name, "manual_fixtures", list(fixture.documents)) for name, fixture in fixtures.items())]:
                        row = {**cell, "dataset": dataset, "construction": construction,
                               "comparison_id": comparison_id, "acceptance_eligible": False}
                        try:
                            if unsupported:
                                raise UnsupportedCondition(unsupported)
                            tick = perf_counter()
                            result = model.evaluate(docs, **kwargs, trace_limit=args.trace_limit)
                            row.update(status="complete", evaluation=compact_evaluation(result, args.trace_limit),
                                       evaluation_wall_seconds=perf_counter() - tick)
                            del result
                        except UnsupportedCondition as error:
                            row.update(status="unsupported", reason=str(error))
                        report["records"].append(row)
                    report["elapsed_seconds"] = perf_counter() - started
                    report["coverage"] = _coverage(report, plan)
                    atomic_json(args.output, report)
                if not unsupported:
                    if model.fingerprint() != frozen:
                        raise RuntimeError(f"Frozen model mutated during evaluation: {group}")
                    if args.prompt is not None:
                        report["generation"] = model.generate(args.prompt, max_steps=args.max_steps)
                    if args.save_model:
                        saved = model.save(args.save_model)
                        report["saved_model"] = {"path": str(args.save_model), "sha256": file_digest(args.save_model),
                                                 "model_report": saved}
                del model
            report["aggregates"], report["matched_comparisons"] = summarize(report["records"], tuple(args.seeds))
        report["source_verification"] = {"status": "error", "reason": "End-of-run source/assets verification did not finish"}
        report["sources_end"] = source_report()
        changed = sorted(key for key in report["sources"].keys() | report["sources_end"].keys()
                         if report["sources"].get(key) != report["sources_end"].get(key))
        report["source_verification"] = {"status": "failed" if changed else "passed", "changed_sections": changed}
        if changed:
            raise RuntimeError("Sources/assets changed during run: " + ", ".join(changed))
        report["acceptance"] = acceptance_report(report["records"], report.get("manual_preflight"), seeds=tuple(args.seeds))
        report["status"] = "complete"
    except BaseException as error:
        report["status"] = "error"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        report["coverage"] = _coverage(report, plan)
        report["elapsed_seconds"] = perf_counter() - started
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        report["report_payload_sha256"] = fingerprint({k: v for k, v in report.items()
                                                      if k not in {"report_payload_sha256", "arguments"}})
        atomic_json(args.output, report)
    return report


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    preliminary = parser.parse_args(argv)
    if preliminary.limited_child and not in_capped_job():
        parser.error("--limited-child requires a real capped Windows Job Object")
    # A child may reuse only its already-open limiter log, never any input,
    # JSON/checkpoint or protected path. All path checks run in both processes.
    args = validate_arguments(preliminary, parser)
    if not in_capped_job():
        if os.name != "nt":
            parser.error("This CLI requires Windows tools/limited_run.py; no unbounded fallback")
        command = [sys.executable, "-B", str(ROOT / "tools/limited_run.py"),
                   "--ram-pct", str(args.ram_pct), "--cpu-pct", str(args.cpu_pct),
                   "--log", str(args.output.with_suffix(".run.log")), "--", sys.executable, "-B",
                   str(Path(__file__).resolve()), *argv, "--limited-child"]
        environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        return subprocess.run(command, env=environment, check=False).returncode
    execute(args)
    print(f"complete: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

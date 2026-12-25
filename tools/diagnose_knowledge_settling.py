#!/usr/bin/env python3
"""Measure live knowledge-pack settling without teaching on evaluation labels.

This is a diagnostic of *one existing authentic pack* and its pinned feature
capture, not a trainer, synthetic feature producer, or claim of full parity.
The same checkpoint is reloaded for every arm; no checkpoint is saved. The
existing organism evaluation guard disables plasticity. Stateful warmup retains
forward state inside that guard; rollback warmup discards every presentation;
reference-chemistry warmup uses the integrated organism's existing causal
ablation (transmitter actuators held at reference, ATP/sleep still live).
The latter is NOT a complete clamp of all chemistry or production behavior.

Full 16x1024 runs require the project resource limiter/budget. The report is
append-only JSONL and flushes each checkpoint so failed/partial runs are visible.
No held-out row selects calibration, warmup inputs, thresholds or trainer.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

ARMS = ("continuous", "rollback", "reference_chemistry")


def _number(value: Any) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"non-finite diagnostic measurement: {value!r}")
    return v


def interval(values: list[float]) -> dict[str, Any]:
    """Absent observations are not zeros and cannot certify a corridor."""
    values = [_number(v) for v in values]
    if not values:
        return {"samples": 0, "min": None, "max": None}
    return {"samples": len(values), "min": min(values), "max": max(values)}


def zone_corridors(ticks: list[dict], n_zones: int) -> list[dict]:
    """Learn a descriptive active-zone rate corridor from TRAIN observations only."""
    active = [[] for _ in range(n_zones)]
    for tick in ticks:
        zones = tick["zones"]
        if [z["zone"] for z in zones] != list(range(n_zones)):
            raise ValueError("all zone identities must occur exactly once per tick")
        for z in zones:
            if z["active"]:
                r = _number(z["rate"])
                if not 0 <= r <= 1:
                    raise ValueError("rate outside [0,1]")
                active[z["zone"]].append(r)
    return [{"zone": z, **interval(values)} for z, values in enumerate(active)]


def assess_zone_window(ticks: list[dict], corridors: list[dict], tol: float) -> dict:
    """Check all *active* observations, and demand every zone has support.

    Inactive columns are not counted as calibrated zero-rate samples. This
    rejects the false pass in which an unobserved (or uncalibrated) zone is
    silently discarded. A missing corridor cannot certify x.
    """
    if not math.isfinite(tol) or tol < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    observed = zone_corridors(ticks, len(corridors))
    missing_cal = [z["zone"] for z in corridors if not z["samples"]]
    missing_obs = [z["zone"] for z in observed if not z["samples"]]
    violations = []
    for i, t in enumerate(ticks):
        for z, c in zip(t["zones"], corridors, strict=True):
            if z["zone"] != c["zone"]:
                raise ValueError("misaligned zone corridor")
            if z["active"] and c["samples"]:
                value = _number(z["rate"])
                if not float(c["min"]) - tol <= value <= float(c["max"]) + tol:
                    violations.append({"tick_index": i, "tick": t["tick"], "zone": z["zone"],
                                       "observed_rate": value, "min": c["min"], "max": c["max"]})
    return {"pass": bool(ticks) and not missing_cal and not missing_obs and not violations,
            "ticks": len(ticks), "missing_calibration": missing_cal,
            "missing_observation": missing_obs, "violations": violations,
            "observed_corridors": observed}


def assess_feature_window(rows: list[dict], corridors: dict[str, dict], tol: float) -> dict:
    if not corridors:
        raise ValueError("feature corridors required")
    if not math.isfinite(tol) or tol < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    violations = []
    for i, row in enumerate(rows):
        for key, limits in corridors.items():
            value = _number(row["block_norms"][key])
            if not float(limits["min"]) - tol <= value <= float(limits["max"]) + tol:
                violations.append({"row_index": i, "pair": row["pair"], "block": key,
                                   "value": value, "min": limits["min"], "max": limits["max"]})
    return {"pass": bool(rows) and not violations, "rows": len(rows),
            "violations": violations}


def settling_result(checkpoints: list[dict], ticks: list[dict], warmup_rows: list[dict],
                    corridors: list[dict], feature_corridors: dict[str, dict],
                    *, stable_ticks: int, zone_tol: float, feature_tol: float,
                    continuous: bool, pretrain_seconds: float | None = None) -> dict:
    """Earliest *observed presentation boundary* with strict suffix retention.

    Require full train16 accuracy, all-zone corridor compliance for the
    remaining physical ticks, feature corridor compliance on every remaining
    presentation, and a predeclared number of subsequent ticks. Held-out
    evaluation is separately reported at fixed endpoints, not used to select x.
    A later boundary cannot establish physical-tick minimum between samples.
    """
    if stable_ticks < 1:
        raise ValueError("stable_ticks must be positive")
    if not checkpoints or checkpoints[0]["physical_ticks"] != 0:
        raise ValueError("zero-tick checkpoint required")
    offsets = [(c["physical_ticks"], c["presentations"]) for c in checkpoints]
    if offsets != sorted(set(offsets)) or offsets[-1] != (len(ticks), len(warmup_rows)):
        raise ValueError("checkpoint offsets do not match trace lengths")
    if any(n < 0 or p < 0 or n > len(ticks) or p > len(warmup_rows) for n, p in offsets):
        raise ValueError("checkpoint offsets out of bounds")
    if pretrain_seconds is not None and _number(pretrain_seconds) <= 0:
        raise ValueError("pretrain duration must be positive")
    tick_seconds = [_number(t["seconds"]) for t in ticks]
    if any(v < 0 for v in tick_seconds):
        raise ValueError("negative tick duration")
    x = None
    candidate_results = []
    for index, cp in enumerate(checkpoints):
        n = cp["physical_ticks"]
        p = cp["presentations"]
        suffix_check = assess_zone_window(ticks[n:], corridors, zone_tol)
        feature_check = assess_feature_window(warmup_rows[p:], feature_corridors, feature_tol)
        # Compare absolute accuracy (16/16), not merely preservation of a
        # degraded starting score, and include event coverage.
        retention = all(z["train_correct"] == 16 and z["train_total"] == 16
                        and z["train_eventful"] == 16 and z["train_feature_pass"]
                        for z in checkpoints[index:])
        candidate = continuous and retention and len(ticks) - n >= stable_ticks and suffix_check["pass"] and feature_check["pass"]
        candidate_results.append({"physical_ticks": n, "presentations": p,
                                  "train_retained": retention, "stable_ticks": len(ticks) - n,
                                  "zone_corridor": suffix_check,
                                  "feature_corridor": feature_check, "pass": candidate})
        if candidate and x is None:
            x = n
    mean_tick_seconds = sum(tick_seconds) / len(tick_seconds) if tick_seconds else None
    elapsed_x = None if x is None else sum(tick_seconds[:x])
    return {"status": "OBSERVED_BOUNDARY" if x is not None else "NOT_ESTABLISHED",
            "x_ticks": x, "x_is_observed_upper_bound": x is not None,
            "minimum_between_presentations_not_identified": x not in (0, None),
            "candidate_boundaries": candidate_results,
            "physical_tick_count": len(ticks), "continuous_trace": continuous,
            "mean_tick_seconds": mean_tick_seconds,
            "tick_seconds_through_x": elapsed_x,
            "x_times_mean_tick_seconds": None if x is None or mean_tick_seconds is None else x * mean_tick_seconds,
            "pretrain_seconds": pretrain_seconds,
            "tick_only_cost_ratio_to_pretrain": None if elapsed_x is None or pretrain_seconds is None else elapsed_x / pretrain_seconds,
            "cost_scope": "actual instrumented physical ticks; excludes import, evaluation, and non-tick overhead"}


def frame_observation(frame, seconds: float, n_zones: int) -> dict:
    """Only immutable, fresh frame values (never cached inactive column state)."""
    import torch

    spikes = frame.spikes_by_zone.detach()
    if spikes.ndim != 3 or spikes.shape[0] != n_zones or spikes[0].numel() == 0:
        raise ValueError("missing/invalid all-zone physical spike frame")
    if not bool(torch.isfinite(spikes).all()):
        raise ValueError("nonfinite physical spike frame")
    active = set(map(int, frame.active_zone_ids))
    if not active <= set(range(n_zones)):
        raise ValueError("invalid active zone IDs")
    counts = torch.count_nonzero(spikes.reshape(n_zones, -1), dim=1).cpu().tolist()
    opportunities = int(spikes[0].numel())
    if any(counts[z] for z in range(n_zones) if z not in active):
        raise ValueError("inactive zone has nonzero spikes; cannot attribute fresh support")
    chemical = frame.chemistry
    zonal = None
    globals_ = None
    if chemical is not None:
        if int(chemical.tick_id) != int(frame.tick_id):
            raise ValueError("chemistry frame is stale")
        if tuple(chemical.zone_state.shape) != (n_zones, 3):
            raise ValueError("invalid all-zone ATP/Ado/load")
        zonal = chemical.zone_state.detach().cpu().tolist()
        globals_ = {str(k): _number(v) for k, v in chemical.global_state.items()}
    source = frame.mesh_final_source
    winners = None
    if source is not None:
        source = source.detach().reshape(-1).cpu()
        if source.dtype.is_floating_point and (not bool(torch.isfinite(source).all()) or not bool((source == source.round()).all())):
            raise ValueError("nonintegral or nonfinite final source")
        if bool(((source < -2) | (source >= n_zones)).any()):
            raise ValueError("invalid mesh final source")
        winners = {"zones": [int((source == z).sum()) for z in range(n_zones)],
                   "recurrent": int((source == -2).sum()), "silent": int((source == -1).sum())}
    return {"tick": int(frame.tick_id), "seconds": _number(seconds),
            "chemistry_actuators": globals_, "chemistry_phase": None if chemical is None else str(chemical.phase),
            "mesh_final_sources": winners,
            "zones": [{"zone": z, "active": z in active, "spikes": int(counts[z]),
                       "opportunities": opportunities,
                       "rate": counts[z] / opportunities if z in active else None,
                       "atp": None if zonal is None else _number(zonal[z][0]),
                       "ado": None if zonal is None else _number(zonal[z][1]),
                       "load": None if zonal is None else _number(zonal[z][2])}
                      for z in range(n_zones)]}


@contextmanager
def observe_ticks(core, rows: list[dict], synchronize=None):
    """Observe every actual life.tick, including query preparation."""
    life = core._require_life()
    original = life.tick

    def observe(*args, **kwargs):
        before = int(core.chemistry.tick)
        if int(core.moe_cortex.global_clock_tick) != before:
            raise ValueError("organism clocks differ before physical tick")
        if synchronize is not None:
            synchronize()
        started = time.perf_counter()
        out = original(*args, **kwargs)
        if synchronize is not None:
            synchronize()
        seconds = time.perf_counter() - started
        now = int(core.chemistry.tick)
        if now != before + 1 or int(core.moe_cortex.global_clock_tick) != now:
            raise ValueError("expected exactly one synchronised physical tick")
        frames = tuple(out.zone_event_frames)
        if len(frames) != 1 or int(frames[0].tick_id) != now:
            raise ValueError("missing, duplicate, or stale tick frame")
        rows.append(frame_observation(frames[0], seconds, int(core.moe_cortex.n_columns)))
        return out

    with patch.object(life, "tick", observe):
        yield


def measure(core, row, kp, *, cached=None, transactional=True):
    ticks = []
    context = core.evaluation_context() if transactional else nullcontext()
    with context:
        initial_tick = int(core.chemistry.tick)
        with observe_ticks(core, ticks):
            started = time.perf_counter()
            result = kp._live_forward(core, row, row["branch"], transactional=False)
            wall = time.perf_counter() - started
        if not ticks or int(core.chemistry.tick) - initial_tick != len(ticks):
            raise ValueError("physical tick trace does not cover the presentation")
        frames = tuple(result["out"].zone_event_frames)
        if not frames or any(f.mesh_final_source is None for f in frames):
            raise ValueError("decoder final-source evidence missing")
        # SLL.last_mesh_winner_count is opt-in telemetry; derive source count
        # directly from the actual decoder frames to avoid false zero support.
        decoder_winners = sum(int((f.mesh_final_source >= 0).sum()) for f in frames)
        feature = result["feature"].float()
        block_norms = {k: _number(feature[a:b].norm()) for k, (a, b) in kp.FEATURE_LAYOUT.items()}
        block_norms["feature_516"] = _number(feature.norm())
        delta = None if cached is None else _number((feature - cached.float().cpu()).norm())
        predicted = result["predicted_id"]
        # The target is used here for scoring only, never supplied to learning.
        score = {"pair": row["pair"], "prompt": row["prompt"], "answer": row["answer"],
                 "split": row["split"], "branch": row["branch"], "predicted_id": predicted,
                 "prediction": result["predicted_text"], "correct": predicted == int(row["target_id"]),
                 "eventful": decoder_winners > 0 and result["zonal_spikes"] > 0,
                 "zonal_spikes": result["zonal_spikes"], "decoder_mesh_final_zonal_winners": decoder_winners,
                 "legacy_winner_telemetry": result["mesh_winners"],
                 "block_norms": block_norms, "feature_sha256": result["feature_sha256"],
                 "feature_l2_from_cached_row": delta, "physical_ticks": len(ticks),
                 "presentation_seconds": wall, "ticks": ticks}
    return score


def score_rows(core, data, kp, split):
    rows = []
    flat_features = data["features"].reshape(-1, kp.FEATURE_DIM)
    for i, row in enumerate(data["examples"]):
        if row["split"] == split and row["branch"] == "shift_on":
            rows.append(measure(core, row, kp, cached=flat_features[i]))
    return {"correct": sum(r["correct"] for r in rows),
            "eventful": sum(r["eventful"] for r in rows),
            "total": len(rows), "rows": rows}


def set_probe_seed(core, seed: int):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    core._ensure_local_python_rng().seed(seed)
    # Checkpoint-owned noise generators intentionally remain restored, rather
    # than silently changing the learned trajectory's stochastic contract.


def run(args, emit):
    import torch
    from ziwago.cognition.language.role_vsa import operator_sha256
    import train_knowledge_pack as kp

    pack_sha = kp.sha256_file(args.pack)
    capture_sha = kp.sha256_file(args.feature_data)
    data = torch.load(str(args.feature_data), map_location="cpu", weights_only=True)
    data = kp.load_feature_data(args.feature_data, data["base_checkpoint_sha256"], operator_sha256())
    train_indices = [i for i, r in enumerate(data["examples"])
                     if r["split"] == "train16" and r["branch"] == "shift_on"]
    train = [data["examples"][i] for i in train_indices]
    # The trainer cache includes several splits; use training-only statistics
    # here, never the manifest's mixed train/heldout aggregate corridor.
    train_features = data["features"].reshape(-1, kp.FEATURE_DIM)[train_indices]
    feature_corridors = kp.feature_norm_corridors(train_features)

    def fresh(seed):
        core = kp.build_core(ROOT, seed)
        receipt = core.load_knowledge_pack(args.pack, transactional=False, mmap=True,
                                           adopt_checkpoint_tensors=False)
        if (receipt.get("base_checkpoint_sha256") != data["base_checkpoint_sha256"]
                or receipt.get("feature_data_sha256") != capture_sha):
            raise ValueError("capture/pack provenance mismatch")
        if core.moe_cortex.w_router.device.type != "cpu":
            raise ValueError("this tick-timing runner is CPU-only")
        set_probe_seed(core, seed)
        return core

    emit({"stage": "start", "pack_sha256": pack_sha, "capture_sha256": capture_sha,
          "seeds": args.seeds, "arms": args.arms, "reference_seed": args.reference_seed,
          "warmup_presentations": args.presentations, "stable_ticks": args.stable_ticks,
          "zone_tol": args.zone_tol, "feature_tol": args.feature_tol,
          "device": "cpu", "scope": "plasticity_off, fixed train-only warmup sequence",
          "seed_scope": "constructor plus global Python/NumPy/Torch and organism-local Python after import; checkpoint-owned noise generators retained",
          "warmup_prepare_policy": "native _live_forward: release_fast_spike_adaptation, reset_for_new_stimulus; shared across arms",
          "heldout_policy": "shift_on fixed endpoints, scoring only",
          "reference_chemistry_scope": "production chemistry_actuation_enabled=False; transmitter actuators reference, natural ATP/sleep retained"})

    core = fresh(args.reference_seed)
    with core.evaluation_context():
        baseline = score_rows(core, data, kp, "train16")
    zone_reference = zone_corridors([t for r in baseline["rows"] for t in r["ticks"]], 16)
    emit({"stage": "calibration", "source": "live reference seed, training probes only; not external per-zone capture parity",
          "zone_corridors": zone_reference, "feature_corridors": feature_corridors,
          "raw_train_reference": baseline})
    del core
    gc.collect()

    for seed in args.seeds:
        initial_signature = None
        for arm in args.arms:
            core = fresh(seed)
            weight_before = kp.freeze_fingerprint(core)
            projector_before = kp.tensor_sha256(core.spiking_language_loop.w_projector)
            apical_before = [kp.tensor_sha256(c.dendrite.w_apical_gate) for c in core.moe_cortex.columns]
            ticks = []
            warmups = []
            checkpoints = []
            with core.evaluation_context():
                # Checkpoint t=0 for this arm is the imported organism BEFORE
                # any intervention. Subsequent reference arm turns its
                # chemistry actuators off; endpoint scores use normal live
                # actuators to test whether settling survived after release.
                heldout_before = score_rows(core, data, kp, "heldout8")
                baseline = score_rows(core, data, kp, "train16")
                signature = [(r["pair"], r["feature_sha256"], r["predicted_id"])
                             for group in (baseline, heldout_before) for r in group["rows"]]
                if initial_signature is None:
                    initial_signature = signature
                elif signature != initial_signature:
                    raise ValueError("same-seed import/initial outputs differ across matched arms")

                def checkpoint(score, p):
                    cp = {"physical_ticks": len(ticks), "presentations": p,
                          "train_correct": score["correct"], "train_total": score["total"],
                          "train_eventful": score["eventful"],
                          "train_feature_pass": assess_feature_window(score["rows"], feature_corridors, args.feature_tol)["pass"]}
                    checkpoints.append(cp)
                    emit({"stage": "checkpoint", "seed": seed, "arm": arm, **cp,
                          "train": score})

                checkpoint(baseline, 0)
                for p in range(args.presentations):
                    old_chemical = bool(core.chemistry_actuation_enabled)
                    core.chemistry_actuation_enabled = arm != "reference_chemistry"
                    try:
                        # No target-learning call in any arm. Rollback control
                        # discards all forward state and RNG after each warmup.
                        sample = measure(core, train[p % len(train)], kp,
                                         transactional=arm == "rollback")
                    finally:
                        core.chemistry_actuation_enabled = old_chemical
                    if arm != "rollback" and ticks and sample["ticks"][0]["tick"] != ticks[-1]["tick"] + 1:
                        raise ValueError("continuous warmup physical timeline has a gap")
                    ticks.extend(sample["ticks"])
                    warmups.append(sample)
                    emit({"stage": "warmup", "seed": seed, "arm": arm,
                          "presentation": p + 1, **sample})
                    checkpoint(score_rows(core, data, kp, "train16"), p + 1)
                heldout_after = score_rows(core, data, kp, "heldout8")
                # Evaluate fingerprints BEFORE the outer rollback: after
                # rollback equality alone would conceal accidental mutations.
                unchanged = (weight_before == kp.freeze_fingerprint(core)
                             and projector_before == kp.tensor_sha256(core.spiking_language_loop.w_projector)
                             and apical_before == [kp.tensor_sha256(c.dendrite.w_apical_gate) for c in core.moe_cortex.columns])
                if not unchanged:
                    raise ValueError("read-only warmup modified protected learned weights")
            result = settling_result(checkpoints, ticks, warmups, zone_reference, feature_corridors,
                                     stable_ticks=args.stable_ticks, zone_tol=args.zone_tol,
                                     feature_tol=args.feature_tol, continuous=arm != "rollback",
                                     pretrain_seconds=args.pretrain_seconds)
            # Heldout is an independent final quality test, not a search knob.
            heldout_pass = (heldout_before["total"] == heldout_after["total"] == 8
                            and heldout_before["eventful"] == heldout_after["eventful"] == 8
                            and heldout_before["correct"] >= 7
                            and heldout_after["correct"] >= heldout_before["correct"])
            x_presentations = next((c["presentations"] for c in checkpoints
                                   if c["physical_ticks"] == result["x_ticks"]), None)
            wall_to_x = (None if x_presentations is None else
                         sum(r["presentation_seconds"] for r in warmups[:x_presentations]))
            emit({"stage": "arm_result", "seed": seed, "arm": arm,
                  "settling": result, "protected_weights_unchanged": unchanged,
                  "warmup_presentation_seconds": sum(r["presentation_seconds"] for r in warmups),
                  "presentation_wall_seconds_through_x": wall_to_x,
                  "presentation_cost_ratio_to_pretrain": (None if wall_to_x is None or args.pretrain_seconds is None else wall_to_x / args.pretrain_seconds),
                  "heldout_before": heldout_before, "heldout_after": heldout_after,
                  "heldout_retained": heldout_pass,
                  "acceptance": result["status"] == "OBSERVED_BOUNDARY" and heldout_pass,
                  "attempted_physical_ticks": len(ticks),
                  "retained_physical_ticks": 0 if arm == "rollback" else len(ticks)})
            del core
            gc.collect()
    emit({"stage": "complete", "status": "DIAGNOSTIC_COMPLETE_NOT_A_PARITY_PROOF"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--feature-data", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True, help="new append-only JSONL path")
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261224, 20261225])
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--reference-seed", type=int, default=20261224)
    parser.add_argument("--presentations", type=int, default=4)
    parser.add_argument("--stable-ticks", type=int, default=8)
    parser.add_argument("--zone-tol", type=float, default=1e-6)
    parser.add_argument("--feature-tol", type=float, default=1e-5)
    parser.add_argument("--pretrain-seconds", type=float)
    args = parser.parse_args(argv)
    if (args.presentations < 1 or args.stable_ticks < 1 or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.arms)) != len(args.arms) or any(not 0 <= s < 2**32 for s in [*args.seeds, args.reference_seed])
            or not math.isfinite(args.zone_tol) or args.zone_tol < 0
            or not math.isfinite(args.feature_tol) or args.feature_tol < 0
            or (args.pretrain_seconds is not None and (not math.isfinite(args.pretrain_seconds) or args.pretrain_seconds <= 0))):
        parser.error("presentations/stable-ticks must be positive; unique valid seeds/arms; finite tolerances/cost")
    if not args.pack.is_file() or not args.feature_data.is_file():
        parser.error("authentic pack and pinned feature-data files are required")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as report:
        def emit(record):
            report.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            report.flush()
        try:
            run(args, emit)
        except Exception as exc:
            emit({"stage": "blocked", "status": "PARTIAL_OR_NOT_RUN",
                  "error_type": type(exc).__name__, "error": str(exc)})
            print(f"Diagnostic incomplete: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

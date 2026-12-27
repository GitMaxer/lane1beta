#!/usr/bin/env python3
"""Bounded reproducible native Hippocampus CA3 transient-read experiment.

Uses fresh CPU-native Hippocampus instances and the actual ca3_store and
ca3_retrieve methods. The sample bank is synthetic balanced binary patterns,
not a Flat/G3 checkpoint, language, physiological path or assimilation study.
Only DEV labels fit the fixed early read window. No label reaches inference.
A separate target-blind nearest-bank diagnostic tests false admissions; CA3
itself has no documented abstention result. Nothing here writes a live owner.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import numbers
import operator
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from tools.probes.cam_research.cam_retrieval import fit_read_window, native_ca3_trajectory, read_at_window


def _int(v, name, lo, hi):
    if isinstance(v, (bool, np.bool_)):
        raise ValueError(f"{name} must be integer")
    try:
        a = operator.index(v)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be integer") from exc
    if not lo <= a <= hi:
        raise ValueError(f"{name} outside [{lo}, {hi}]")
    return a


def _real(v, name, lo, hi):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real):
        raise ValueError(f"{name} must be real")
    try:
        a = float(v)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(a) or not lo <= a <= hi:
        raise ValueError(f"{name} outside [{lo}, {hi}]")
    return a


def _unique(values, name):
    v = tuple(values)
    if not v or len(v) != len(set(v)):
        raise ValueError(f"{name} must be nonempty and unique")
    return v


def _json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _tensor_digest(x):
    a = x.detach().cpu().contiguous().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    return _json_digest({"dtype": str(a.dtype), "shape": list(a.shape),
                         "bytes": hashlib.sha256(a.tobytes(order="C")).hexdigest()})


def _row_ids(x):
    # Each row has an exact binary identity independent of array strides.
    return tuple(_tensor_digest(np.asarray(row, dtype=np.uint8)) for row in x)


def _ca3_receipt(h):
    """Explicitly scoped CA3 retrieval owners, not a whole-organism snapshot."""
    return {
        "w_ca3": _tensor_digest(h.w_ca3), "w_ca3_assoc": _tensor_digest(h.w_ca3_assoc),
        "w_ca3_seq": _tensor_digest(h.w_ca3_seq),
        "prev_ca3_act": None if h._prev_ca3_act is None else _tensor_digest(h._prev_ca3_act),
        "rng": _tensor_digest(h._rng.get_state()), "clock_tick": h.tick_n,
        "gamma_slot_ms": h.gamma_slot_ms, "theta": h.theta_osc(),
        "ach": getattr(h, "_ach", 1.), "adenosine": h.adenosine,
        "n_stored": h.n_stored, "native_capacity": h.capacity,
        "cfg": asdict(h.cfg),
    }


def _source_provenance():
    paths = ("tools/probes/cam_native_ca3_frontier.py", "tools/probes/cam_research/cam_retrieval.py",
             "ziwago/memory/hippocampus.py", "ziwago/config.py")
    files = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              check=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        head = None
    return {"git_head": head, "source_files_sha256": files,
            "numpy": np.__version__, "torch": str(torch.__version__),
            "device": "cpu", "dtype": "torch.float32", "torch_threads": torch.get_num_threads()}


def _balanced_bank(rng, width, count, overlap):
    """Sample unique balanced patterns with an explicit optional shared base.

    At nonzero requested signed overlap, choose a fixed number of 1→0 and
    0→1 swaps from one balanced base. Expected between-pattern signed cosine
    in the bipolar representation is approximately requested overlap after
    integer rounding; actual signed/absolute overlap are measured later.
    """
    half = width // 2
    base = rng.choice(width, size=half, replace=False)
    other = np.setdiff1d(np.arange(width), base)
    swaps = int(round((1.-math.sqrt(overlap))*width/4.))
    possibilities = math.comb(width, half) if overlap == 0. else math.comb(half, swaps)**2
    if possibilities < count:
        raise ValueError("requested overlap and population width cannot support unique known/unknown patterns")
    rows, seen = [], set()
    for _ in range(max(256, 64*count)):
        a = np.zeros(width, dtype=np.float32)
        if overlap == 0.:
            a[rng.choice(width, size=half, replace=False)] = 1.
        else:
            a[base] = 1.
            a[rng.choice(base, size=swaps, replace=False)] = 0.
            a[rng.choice(other, size=swaps, replace=False)] = 1.
        identity = a.tobytes()
        if identity not in seen:
            rows.append(a); seen.add(identity)
            if len(rows) == count:
                return np.stack(rows), swaps if overlap > 0 else None
    raise ValueError("unique pattern generation exceeded bounded retry budget")


def _corrupt(patterns, rng, nflip):
    # One permutation per row, deterministic across noise levels for a seed.
    # The first nflip bits provide nested corruptions across noise conditions.
    cue = patterns.copy()
    mask = np.zeros_like(cue, dtype=bool)
    for i, row in enumerate(mask):
        row[rng.permutation(cue.shape[1])[:nflip]] = True
        cue[i, row] = 1.-cue[i, row]
    return cue, mask


def _overlap_stats(bank, known_cues):
    if len(bank) == 1:
        return {"mean_signed_bipolar_overlap": None,
                "mean_abs_bipolar_overlap": None,
                "mean_nearest_other_cue_similarity": None,
                "mean_cue_target_margin": None}
    b = 2.*bank.astype(np.float64)-1
    gram = b @ b.T / bank.shape[1]
    offdiag = gram[np.triu_indices(len(bank), 1)]
    cue_match = (known_cues[:, None, :] == bank[None, :, :]).mean(-1)
    expected = cue_match.diagonal().copy()
    np.fill_diagonal(cue_match, -np.inf)
    # These are observed input geometry diagnostics, NOT inference features.
    nearest = cue_match.max(1)
    return {"mean_signed_bipolar_overlap": float(offdiag.mean()),
            "mean_abs_bipolar_overlap": float(np.abs(offdiag).mean()),
            "mean_nearest_other_cue_similarity": float(nearest.mean()),
            "mean_cue_target_margin": float((expected-nearest).mean())}


def _fixture(*, width, load, seed, noise, overlap, ach, ado, tick,
             ca3_steps, cue_gain, unknown_count):
    # Separate deterministic streams for bank and corruption, independent of
    # which noise cell is evaluated and of native owner's torch RNG.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    all_patterns, swaps = _balanced_bank(rng, width, load+unknown_count, overlap)
    bank, unknown_patterns = all_patterns[:load], all_patterns[load:]
    nflip = int(round(noise * width))
    cues, corruption = _corrupt(all_patterns, np.random.default_rng(
        np.random.SeedSequence([seed, 1])), nflip)
    h = Hippocampus(HippocampusCfg(n_ec=8, n_dg=16, n_ca3=width, ca3_steps=ca3_steps), seed=seed)
    if h.w_ca3.dtype != torch.float32 or h.w_ca3.device.type != "cpu":
        raise ValueError("reference requires CPU float32 native owner")
    with torch.no_grad():
        for row in bank:
            h.ca3_store(torch.from_numpy(row))
            # This experiment studies isolated pattern completion, not a
            # fabricated temporal trajectory between independent memories.
            h.reset_ca3_sequence()
    if h.n_stored != load or bool(torch.any(h.w_ca3_seq != 0)):
        raise RuntimeError("actual native isolated CA3 write did not match experiment")
    h._ach = ach
    h.adenosine = ado
    h.tick_n = tick  # assigned isolated fixture clock; no physical step executed
    owner_before = _ca3_receipt(h)
    before_metrics = dict(h.last_ca3_metrics)
    global_rng = torch.random.get_rng_state().clone()
    q = torch.from_numpy(cues.copy())
    with torch.no_grad():
        trajectory = native_ca3_trajectory(h, q, cue_gain)
        if _ca3_receipt(h) != owner_before or h.last_ca3_metrics != before_metrics:
            raise RuntimeError("read-only CA3 trajectory mutated its owner")
        final = h.ca3_retrieve(q, cue_gain)  # actual production operator
    final_metrics = dict(h.last_ca3_metrics)
    if _ca3_receipt(h) != owner_before or not torch.equal(torch.random.get_rng_state(), global_rng):
        raise RuntimeError("native retrieval changed weights, clock or RNG")
    if not torch.equal((trajectory[-1] > 0).float(), final):
        raise RuntimeError("native terminal parity failed")
    if not torch.equal(q, torch.from_numpy(cues)):
        raise RuntimeError("native retrieval mutated input cue")
    trace = trajectory.detach().cpu().numpy()
    final = final.detach().cpu().numpy().astype(bool)
    known_ids = _row_ids(bank)
    unknown_ids = _row_ids(unknown_patterns)
    cue_ids = _row_ids(cues)
    record = {"seed": seed, "bank_sha256": _tensor_digest(bank),
              "unknown_patterns_sha256": _tensor_digest(unknown_patterns),
              "query_sha256": _tensor_digest(cues), "corruption_sha256": _tensor_digest(corruption),
              "owner_receipt": owner_before, "ca3_owner_sha256": _json_digest(owner_before),
              "native_final_metrics": final_metrics,
              "native_terminal_parity": True, "trajectory_owner_read_only": True,
              "known_target_row_ids": known_ids, "unknown_row_ids": unknown_ids,
              "query_row_ids": cue_ids,
              "unknown_exact_cue_matches_known_bank": sum(x in set(known_ids) for x in cue_ids[load:]),
              "unknown_cue_matches_known_cue": sum(x in set(cue_ids[:load]) for x in cue_ids[load:]),
              "known_duplicate_cue_count": load-len(set(cue_ids[:load])),
              "shared_base_swaps_per_polarity": swaps,
              "actual_noise_bits": nflip, "exact_native_iterations": trace.shape[0]-1,
              **_overlap_stats(bank, cues[:load])}
    return trace, final, bank, cues, record


def _arm_metrics(binary, bank, cues, threshold):
    p, width = bank.shape
    binary = np.asarray(binary, dtype=bool)
    if binary.shape != cues.shape or len(binary) <= p:
        raise ValueError("candidate output must cover matched known/unknown queries")
    y = bank.astype(bool)
    ok = binary[:p] == y
    corrupted = cues[:p].astype(bool) != y
    # The bank itself is the only retrieval reference; no correct target
    # identity is passed into this nearest-neighbor gate. (Native CA3 does
    # not itself use this gate; it always emits a binary population.)
    similarities = (binary[:, None, :] == y[None, :, :]).mean(-1)
    best = similarities.max(1)
    admitted = best >= threshold
    winner = similarities == best[:, None]
    unique = winner.sum(1) == 1
    correct_index = winner[np.arange(p), np.arange(p)]
    exact = ok.all(1)
    return {
        "known_count": p, "unknown_count": len(binary)-p, "known_bits": p*width,
        "correct_known_bits": int(ok.sum()), "exact_known_patterns": int(exact.sum()),
        "corrupted_known_bits": int(corrupted.sum()),
        "corrected_corrupted_bits": int(ok[corrupted].sum()),
        "initially_correct_known_bits": int((~corrupted).sum()),
        "damaged_initially_correct_bits": int((~ok[~corrupted]).sum()),
        "known_admitted": int(admitted[:p].sum()),
        "known_unique_correct_admitted": int((admitted[:p] & unique[:p] & correct_index).sum()),
        "known_wrong_or_tied_admitted": int((admitted[:p] & ~(unique[:p] & correct_index)).sum()),
        "unknown_exact_bank_match": int((best[p:] == 1.).sum()),
        "unknown_false_admitted": int(admitted[p:].sum()),
        "bit_accuracy": float(ok.mean()), "exact_pattern_recall": float(exact.mean()),
        "unknown_false_admission_rate": float(admitted[p:].mean()),
    }


def _mean_se(values):
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "seed_standard_error": (
        float(arr.std(ddof=1)/math.sqrt(len(arr))) if len(arr) >= 2 else None),
        "independent_seeds": len(arr)}


def _aggregate(rows):
    keys = ("known_count", "unknown_count", "known_bits", "correct_known_bits",
            "exact_known_patterns", "corrupted_known_bits", "corrected_corrupted_bits",
            "initially_correct_known_bits", "damaged_initially_correct_bits", "known_admitted",
            "known_unique_correct_admitted", "known_wrong_or_tied_admitted",
            "unknown_exact_bank_match", "unknown_false_admitted")
    counters = {k: sum(row[k] for row in rows) for k in keys}
    def ratio(a, b):
        return counters[a]/counters[b] if counters[b] else None
    return {**counters, "bit_accuracy": ratio("correct_known_bits", "known_bits"),
            "exact_pattern_recall": ratio("exact_known_patterns", "known_count"),
            "known_admission_rate": ratio("known_admitted", "known_count"),
            "known_unique_correct_admission_rate": ratio("known_unique_correct_admitted", "known_count"),
            "unknown_exact_match_rate": ratio("unknown_exact_bank_match", "unknown_count"),
            "unknown_false_admission_rate": ratio("unknown_false_admitted", "unknown_count"),
            "corrupted_bit_correction_rate": ratio("corrected_corrupted_bits", "corrupted_known_bits"),
            "clean_bit_damage_rate": ratio("damaged_initially_correct_bits", "initially_correct_known_bits")}


def run_frontier(*, width=64, loads=(8, 16, 32), noises=(.2,), overlaps=(0., .3),
                 dev_seeds=(20261227, 20261228, 20261229),
                 test_seeds=(20261230, 20261231, 20261232), ach=1., ado=0.,
                 tick=0, ca3_steps=6, cue_gain=.1, unknown_count=None,
                 objective="bit_accuracy", admission_threshold=.95):
    """Run independent synthetic DEV and TEST owner/case batches, no G3.

    One fixed early (strictly before native terminal) iteration per grid cell
    is fitted solely on development known-target rows. TEST banks/cues are
    generated only after selection; exact row identity overlap with DEV is
    explicitly rejected. Same test owner/cues are used across all three arms.
    """
    width = _int(width, "width", 12, 256)
    if width % 2:
        raise ValueError("balanced pattern fixture requires even width")
    loads = _unique((_int(p, "load", 2, 128) for p in loads), "loads")
    noises = _unique((_real(n, "noise", 0., 1.) for n in noises), "noises")
    overlaps = _unique((_real(o, "overlap", 0., 1.) for o in overlaps), "overlaps")
    dev_seeds = _unique((_int(s, "dev seed", 0, 2**31-1) for s in dev_seeds), "dev seeds")
    test_seeds = _unique((_int(s, "test seed", 0, 2**31-1) for s in test_seeds), "test seeds")
    if set(dev_seeds) & set(test_seeds):
        raise ValueError("development and test seeds must be disjoint")
    ach = _real(ach, "ACh", 0., 1.); ado = _real(ado, "adenosine", 0., 1.)
    tick = _int(tick, "fixture tick", 0, 10**8)
    ca3_steps = _int(ca3_steps, "ca3_steps", 2, 32)
    cue_gain = _real(cue_gain, "cue_gain", -2., 2.)
    threshold = _real(admission_threshold, "admission_threshold", 0., 1.)
    if unknown_count is not None:
        unknown_count = _int(unknown_count, "unknown_count", 1, 128)
    if objective not in ("bit_accuracy", "exact_match"):
        raise ValueError("unknown development selection objective")
    if len(dev_seeds)+len(test_seeds)>32:
        raise ValueError("too many seeds for bounded reference")
    cost = sum(p+(p if unknown_count is None else unknown_count) for p in loads)*(
        len(noises)*len(overlaps)*(len(dev_seeds)+len(test_seeds))*width**2*ca3_steps)
    if cost > 1_000_000_000:
        raise ValueError("requested matrix exceeds bounded native CPU reference budget")
    params = {"width": width, "loads": loads, "noises": noises, "overlaps": overlaps,
              "dev_seeds": dev_seeds, "test_seeds": test_seeds, "ach": ach, "ado": ado,
              "fixture_clock_tick": tick, "base_ca3_steps": ca3_steps, "cue_gain": cue_gain,
              "unknown_count_per_seed": "load" if unknown_count is None else unknown_count,
              "objective": objective, "admission_threshold": threshold}
    cells = []
    for p in loads:
        for noise in noises:
            for overlap in overlaps:
                common = dict(width=width, load=p, noise=noise, overlap=overlap,
                              ach=ach, ado=ado, tick=tick, ca3_steps=ca3_steps, cue_gain=cue_gain,
                              unknown_count=p if unknown_count is None else unknown_count)
                dev = [_fixture(seed=seed, **common) for seed in dev_seeds]
                native_steps = {d[0].shape[0]-1 for d in dev}
                if len(native_steps) != 1:
                    raise RuntimeError("native development windows disagree")
                terminal = native_steps.pop()
                dev_trace = np.concatenate([d[0][:, :p].transpose(1, 0, 2) for d in dev])
                dev_y = np.concatenate([d[2] for d in dev])
                policy = fit_read_window(dev_trace, dev_y, candidate_steps=range(1, terminal),
                                         objective=objective)
                # Freeze this immutable policy BEFORE constructing test cases.
                dev_ids = {rowid for d in dev for key in (
                    "known_target_row_ids", "unknown_row_ids", "query_row_ids") for rowid in d[4][key]}
                dev_metrics = {}
                # Development controls use matched banks, one independent seed at a time.
                for name, arm in (("cue_only", lambda d: d[0][0] > 0),
                                  ("fixed_early", lambda d: read_at_window(d[0], policy)>0),
                                  ("native_final", lambda d: d[1])):
                    dev_metrics[name] = _aggregate([_arm_metrics(arm(d), d[2], d[3], threshold) for d in dev])
                test_rows = []
                for seed in test_seeds:
                    tr, actual_final, bank, cues, receipt = _fixture(seed=seed, **common)
                    if receipt["exact_native_iterations"] != terminal:
                        raise RuntimeError("fixed development window unavailable in test")
                    test_ids = {rowid for key in ("known_target_row_ids", "unknown_row_ids", "query_row_ids")
                                for rowid in receipt[key]}
                    if dev_ids & test_ids:
                        raise ValueError("exact development/test pattern or cue collision; use larger width or disjoint seeds")
                    # No target argument to early or final read: actual_final
                    # was already produced by the native owner from cues alone.
                    result = {"cue_only": tr[0] > 0,
                              "fixed_early": read_at_window(tr, policy) > 0,
                              "native_final": actual_final}
                    metrics = {name: _arm_metrics(prediction, bank, cues, threshold)
                               for name, prediction in result.items()}
                    test_rows.append({"receipt": receipt, "arms": metrics})
                summary = {name: _aggregate([row["arms"][name] for row in test_rows])
                           for name in ("cue_only", "fixed_early", "native_final")}
                deltas = {f"early_minus_{control}_{metric}": _mean_se([
                    row["arms"]["fixed_early"][metric]-row["arms"][control][metric]
                    for row in test_rows]) for control in ("cue_only", "native_final")
                    for metric in ("bit_accuracy", "exact_pattern_recall", "unknown_false_admission_rate")}
                negative = [key for key, v in deltas.items() if (
                    v["mean"] > 0 if key.endswith("false_admission_rate") else v["mean"] < 0)]
                cells.append({"load": p, "noise": noise, "requested_overlap": overlap,
                              "native_terminal_iteration": terminal,
                              "fixed_early_selection": asdict(policy), "dev_metrics": dev_metrics,
                              "dev_receipts": [d[4] for d in dev],
                              "test_rows": test_rows, "test_summary": summary,
                              "paired_test_deltas": deltas, "negative_test_comparisons": negative,
                              "dev_test_exact_row_overlap": 0})
    report = {"schema": "ziwago.cam_native_ca3_frontier.v1",
              "status": "DIAGNOSTIC_NOT_ACCEPTED", "parameters": params,
              "provenance": _source_provenance(), "cells": cells,
              "protocol": {"synthetic_data": True, "actual_native_ca3_store_and_retrieve": True,
                           "native_trajectory_matches_actual_terminal": True,
                           "native_trajectory_owner_read_only": True,
                           "native_owner_receipt_scope": "CA3 weights, previous state, RNG, clock, physiology scalars, config, storage counters; not full Flat",
                           "physical_ticks_executed": 0, "internal_retrieval_iterations_not_physical_ticks": True,
                           "assigned_isolated_fixture_clock": True, "sequence_reset_between_independent_patterns": True,
                           "dev_only_fixed_window_selection": True, "test_labels_never_used_for_read_selection": True,
                           "known_bank_nearest_match_diagnostic_only": True,
                           "native_ca3_returns_binary_without_abstention": True,
                           "gated_and_sequence_dynamics_not_tested": True,
                           "no_match_threshold_fixed_before_data": True,
                           "unknown_labels_absent_from_native_training_bank": True,
                           "unknown_cues_same_noise_and_pattern_family_distribution": True,
                           "retention_verified": False, "release_permitted": False,
                           "g3_executed": False, "language_quality_claimed": False}}
    report["report_sha256"] = _json_digest(report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--loads", type=int, nargs="+", default=(8, 16, 32))
    p.add_argument("--noises", type=float, nargs="+", default=(.2,))
    p.add_argument("--overlaps", type=float, nargs="+", default=(0., .3))
    p.add_argument("--dev-seeds", type=int, nargs="+", default=(20261227, 20261228, 20261229))
    p.add_argument("--test-seeds", type=int, nargs="+", default=(20261230, 20261231, 20261232))
    p.add_argument("--ach", type=float, default=1.)
    p.add_argument("--ado", type=float, default=0.)
    p.add_argument("--tick", type=int, default=0)
    p.add_argument("--ca3-steps", type=int, default=6)
    p.add_argument("--cue-gain", type=float, default=.1)
    p.add_argument("--unknown-count", type=int)
    p.add_argument("--objective", choices=("bit_accuracy", "exact_match"), default="bit_accuracy")
    p.add_argument("--admission-threshold", type=float, default=.95)
    p.add_argument("--out", type=Path, help="write new JSON report; never overwrite existing path")
    args = vars(p.parse_args(argv)); out = args.pop("out")
    if out is not None and out.exists():
        p.error("output already exists; choose a fresh path")
    torch.set_num_threads(1)  # CLI-only bounded native CPU reference
    report = run_frontier(**args)
    data = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if out is None:
        print(data, end="")
    else:
        with out.open("x", encoding="utf-8") as f:
            f.write(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

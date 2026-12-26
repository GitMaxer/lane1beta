#!/usr/bin/env python3
"""Controlled native CA3 associative recall; no cortical response generation."""
from __future__ import annotations

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from ziwago.cognition.language.ca3_batch import (
    compile_append_candidate, stage_candidate, native_cleanup_scores, TENSORS, binding,
)
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.parts.banks import ReadoutBanks

# Explicit synthetic coordinate source, not a living organism encoder claim.
COORD = hashlib.sha256(b"native-CA3-controlled-cue-fixture-v1").hexdigest()


def fixture(seed=31, count=18):
    g = torch.Generator().manual_seed(seed)
    q = torch.linalg.qr(torch.randn(64, count + 2, generator=g)).Q.T.contiguous()
    episodes = []
    for i in range(count):
        episodes.append({"cue": q[i + 1].clone(), "coordinate_sha256": COORD,
                         "stimulus_ids": [100 + 5*i, 101 + 5*i], "response_content_ids": [2000 + 5*i],
                         "response_ids": [2000 + 5*i, 2001 + 5*i, 2002 + 5*i],
                         "f_mod": .8 + .04 * i, "source_id": f"controlled-train-{i}",
                         "split": "train", "learning_enabled": True})
    base = DendriticPlateauMatrixReadout(d_vec=64, d_dend=96, max_pos=8, seed=seed)
    assert base.learning_enabled
    prior = ReadoutBanks._imprint_ca3_pole(base, F.normalize(q[0], dim=0), [7, 8], [9], 1.0)
    base.register_episode_trace(prior, [9, 10])
    return base, episodes, q[-1]


def native_serial(base, episodes):
    r = deepcopy(base)
    assert r.learning_enabled
    for ep in episodes:
        assert ep["learning_enabled"] and ep["f_mod"] > 0
        idx = ReadoutBanks._imprint_ca3_pole(r, F.normalize(ep["cue"], dim=0),
                                           ep["stimulus_ids"], ep["response_content_ids"], ep["f_mod"])
        assert r.register_episode_trace(idx, ep["response_ids"]) == "unique"
    return r


def run(seed=31, count=18, variants=3):
    base, episodes, novel = fixture(seed, count)
    source_before = binding(base, {0: "live_experience"}, coordinate_sha256=COORD)
    begin = time.perf_counter()
    serial = native_serial(base, episodes)
    serial_seconds = time.perf_counter() - begin
    begin = time.perf_counter()
    candidate = compile_append_candidate(base, episodes, {0: "live_experience"}, coordinate_sha256=COORD)
    staged = stage_candidate(base, candidate, {0: "live_experience"}, coordinate_sha256=COORD)
    batch_seconds = time.perf_counter() - begin
    # A disposable readout only; no live slot installation, no cortex writes.
    receiver = deepcopy(base)
    for name, value in staged.items():
        setattr(receiver, name, value)
    parity = {name: torch.equal(getattr(receiver, name), getattr(serial, name)) for name in TENSORS}
    if not all(parity.values()) or receiver.w_ca3_episode_links != serial.w_ca3_episode_links:
        raise RuntimeError("batch/native serial append mismatch")
    # Heldout noisy cue variants and partial stimulus-only SDR. Targets are
    # never passed to cleanup; this is recall of learned facts, not new facts.
    heldout_g = torch.Generator().manual_seed(seed + 1000)
    queries, sdr, targets, sequences = [], [], [], []
    for i, ep in enumerate(episodes):
        for j in range(variants):
            queries.append(F.normalize(ep["cue"] + .08 * torch.randn(64, generator=heldout_g), dim=0))
            sdr.append(receiver._compute_cortical_sdr2048(ep["stimulus_ids"][:1]))
            targets.append(i + 1)
            sequences.append(ep["response_ids"])
    cues, qs = torch.stack(queries), torch.stack(sdr)
    scores, predicted = native_cleanup_scores(receiver, cues, qs)
    native_correct = exact_trace = baseline_correct = baseline_no_match = mismatches = 0
    score_error = 0.0
    for i, q in enumerate(cues):
        base.clean_up_stimulus_in_ca3_attractor(q, qs[i])
        baseline_correct += int(base.last_top_pole_idx == targets[i])
        baseline_no_match += int(base.last_top_pole_idx < 0)
        _, poles = receiver.clean_up_stimulus_in_ca3_attractor(q, qs[i])
        idx = receiver.last_top_pole_idx
        native_correct += int(idx == targets[i])
        exact_trace += int(idx >= 0 and receiver.episode_trace(idx) == sequences[i])
        mismatches += int(idx != int(predicted[i]))
        if poles:
            score_error = max(score_error, abs(poles[0][0] - float(scores[i, idx])))
    if mismatches or score_error > 2e-6:
        raise RuntimeError("batched/native cleanup parity mismatch")
    receiver.clean_up_stimulus_in_ca3_attractor(novel, torch.zeros(2048))
    novel_abstention = receiver.last_top_pole_idx == -1
    # Existing live-experience row retained and address unchanged.
    receiver.clean_up_stimulus_in_ca3_attractor(base.w_ca3_attractors[0], base._compute_cortical_sdr2048([7]))
    preserved = receiver.last_top_pole_idx == 0 and receiver.episode_trace(0) == [9, 10]
    if binding(base, {0: "live_experience"}, coordinate_sha256=COORD) != source_before:
        raise RuntimeError("external compiler mutated receiver source")
    return {"status": "CONTROLLED_CA3_NATIVE_RECALL_COMPLETE", "scope":
            "synthetic heldout noisy cue recall of learned episodes; no natural language or live slot import claim",
            "train_episodes": count, "heldout_cue_variants": len(cues),
            "baseline_correct": baseline_correct, "baseline_no_match": baseline_no_match,
            "native_correct": native_correct, "exact_trace_recalled": exact_trace,
            "native_vs_batched_top_index_mismatches": mismatches, "native_score_max_abs_error": score_error,
            "serial_state_batched_exact": parity, "existing_live_episode_preserved": preserved,
            "orthogonal_novel_query_abstained": novel_abstention,
            "serial_native_append_seconds": serial_seconds, "batch_compile_and_validation_seconds": batch_seconds,
            "memory_origin": candidate["manifest"]["memory_origin"], "training_scope": "CA3 append only",
            "live_install": "NOT_RUN; existing universal memory slot must include episode traces and links",
            "candidate_payload_sha256": candidate["manifest"]["payload_sha256"]}, candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists() or args.candidate.exists() or args.report.resolve() == args.candidate.resolve():
        parser.error("use fresh separate output paths")
    torch.set_num_threads(1)
    report, candidate = run()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.candidate.parent.mkdir(parents=True, exist_ok=True)
    with args.candidate.open("xb") as f:
        torch.save(candidate, f)
    loaded = torch.load(str(args.candidate), map_location="cpu", weights_only=True)
    assert loaded["manifest"] == candidate["manifest"]
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

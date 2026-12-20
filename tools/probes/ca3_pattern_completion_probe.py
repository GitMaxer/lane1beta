#!/usr/bin/env python3
"""Measure CA3 cleanup components on exact, paraphrased, and unrelated queries.

One observed Dolly pair trains dendritic, hippocampal, and spiking paths. The
probe then measures cosine, SDR overlap, cleanup score, and the production
apical resolution gate without decoding a response or changing the threshold.
Run through tools/limited_run.py; this is a diagnostic, not a benchmark.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PROBE_DIR = str(Path(__file__).resolve().parent)
if PROBE_DIR not in sys.path:
    sys.path.insert(0, PROBE_DIR)

from mesh_contextual_v2_p3_context_ablation import _select_pairs  # noqa: E402


def _cleanup_components(core, prompt: str) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    with core.evaluation_context():
        readout = core.dendritic_plateau_readout
        strip = " .,!?;:'()[]{}" + chr(34)
        ids = core.encode_text(prompt)
        content_ids = [
            token for token in ids
            if len(core.decode_token(token).strip(strip)) >= 3
            and core.decode_token(token).strip(strip).lower() not in core.CONTENT_STOP
        ] or ids
        q_raw = core.compute_stimulus_vec64(content_ids).detach().float()
        q_norm = F.normalize(q_raw, p=2, dim=0)
        q_sdr = readout._compute_cortical_sdr2048(content_ids, normalize=False)
        attractors = readout.w_ca3_attractors.detach().float()
        recent = core.dialogue_state.recent_pole_vectors

        if not attractors.shape[0]:
            return {
                "content_token_count": len(content_ids), "pole_count": 0,
                "raw_cosine_top": 0.0, "sdr_drive_top": 0.0,
                "sdr_overlap_poles": 0, "cleanup_score_top": 0.0,
                "cleanup_selected_pole": None, "cleanup_accepted": False,
                "production_prepared_cosine": 0.0,
                "production_cleanup_pole_count": 0,
                "apical_trace_status": "no_poles",
            }

        cosine = (attractors @ q_norm.to(attractors)).clamp(min=0.0)
        idf = 1.0 / torch.sqrt(readout.sdr_column_usage.detach().float().to(q_sdr))
        q_weighted = F.normalize(q_sdr.detach().float() * idf + 1e-8, p=2, dim=0)
        row_weighted = readout.w_ca3_sdr.detach().float() * idf
        row_l2 = row_weighted.norm(p=2, dim=1).clamp_min(1e-8)
        raw_sdr_drive = (row_weighted @ q_weighted) / row_l2
        overlap = raw_sdr_drive > 0.0125
        sdr_drive = torch.where(cosine > 0.01, raw_sdr_drive,
                                torch.zeros_like(raw_sdr_drive))
        has_overlap = (sdr_drive > 0.0125).float()
        relevance = cosine * (0.30 + 0.25 * has_overlap) + 0.60 * sdr_drive
        if readout.w_ca3_salience.shape[0] == relevance.shape[0]:
            salience_gate = 1.0 + 0.15 * torch.tanh(
                readout.w_ca3_salience.detach().float() - 1.0)
            scores = relevance * salience_gate
        else:
            scores = relevance
        for pole in (recent or [])[-3:]:
            pole_norm = F.normalize(pole.detach().float().to(attractors), p=2, dim=0)
            recent_match = (attractors @ pole_norm) > 0.92
            weak_retrigger = sdr_drive < 0.155
            scores = torch.where(recent_match & weak_retrigger, scores * 0.45, scores)

        best_score, best_idx = torch.max(scores, dim=0)
        cleanup_vec, cleanup_poles = readout.clean_up_stimulus_in_ca3_attractor(
            q_raw, q_sdr2048=q_sdr, recent_poles=recent)
        observed_score = float(cleanup_poles[0][0]) if cleanup_poles else 0.0

        full_query = core.compute_stimulus_vec64(ids)
        prepared, _, _ = core._prepare_language_query(
            prompt, full_query, use_ngrams=False)
        prepared_cosine = float((attractors @ F.normalize(
            prepared.detach().float().to(attractors), p=2, dim=0)).max())
        actual_poles = core.dendritic_plateau_readout.w_ca3_attractors.shape[0]
        apical = core._language_apical_context(prepared)
        final_pole = None if apical is None else apical.get("pole_idx")
        final_status = ("disabled" if apical is None else
                        str(apical.get("trace_status", "unknown")))

        return {
            "content_token_count": len(content_ids),
            "pole_count": int(actual_poles),
            "raw_cosine_top": float(cosine.max()),
            "sdr_drive_top": float(raw_sdr_drive.max()),
            "sdr_overlap_poles": int(overlap.sum()),
            "sdr_overlap_threshold": 0.0125,
            "cleanup_score_top": float(best_score),
            "cleanup_selected_pole": int(best_idx),
            "cleanup_score_matches_runtime": math.isclose(
                float(best_score), observed_score, rel_tol=1e-5, abs_tol=1e-5),
            "cleanup_runtime_score": observed_score,
            "cleanup_accept_threshold": 0.12,
            "clause_accept_threshold": 0.25,
            "cleanup_accepted": bool(cleanup_poles),
            "cleanup_suppressed_below_threshold": bool(
                not cleanup_poles and float(best_score) < 0.12),
            "cleanup_runtime_semantics_consistent": bool(
                (cleanup_poles and math.isclose(
                    float(best_score), observed_score, rel_tol=1e-5, abs_tol=1e-5))
                or (not cleanup_poles and float(best_score) < 0.12
                    and math.isclose(observed_score, 0.0, abs_tol=1e-8))),
            "cleanup_returned_pole_count": len(cleanup_poles),
            "cleanup_output_cosine_to_selected": float(torch.nn.functional.cosine_similarity(
                F.normalize(cleanup_vec.detach().float().to(attractors), p=2, dim=0).unsqueeze(0),
                F.normalize(attractors[int(best_idx)], p=2, dim=0).unsqueeze(0), dim=1)[0]),
            "production_prepared_cosine": prepared_cosine,
            "apical_resolution_threshold": float(readout.apical_min_resonance),
            "apical_trace_status": final_status,
            "apical_pole_idx": final_pole,
            "apical_cue_available": bool(apical is not None and final_pole is not None
                                          and final_status == "unique"),
            "apical_match_resonance": (float(apical.get("resonance", 0.0))
                                       if apical is not None else 0.0),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "ca3_pattern_completion_20261127.json")
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()

    import torch
    from ziwago.app.data import TokenizedDialogPair
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    torch.set_num_threads(4)
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
        seed=args.seed, auto_load_checkpoint=False, runtime_version=20)
    core = assistant.organism
    if assistant.loaded_checkpoint_info:
        raise RuntimeError("CA3 probe must start without a checkpoint.")
    train_item, heldout_item = _select_pairs(core)
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))
    pair = TokenizedDialogPair(
        source_dataset="dolly15k_p3_ca3_completion_probe",
        stimulus_ids=list(train_item["prompt_ids"]),
        response_ids=list(train_item["response_ids"]),
        quality_reward_hint=1.0, split="train")
    training = core.train_wave_with_neuromodulator_reward(
        [pair], wave_idx=1,
        training_modules=["spiking", "dendritic", "hippocampus"])
    apical_feedback_default = bool(getattr(core, "apical_feedback_enabled", False))
    if not apical_feedback_default:
        raise RuntimeError("Fresh v20 must wire CA3 apical feedback by default.")

    queries = [
        ("train_exact", train_item["prompt"]),
        ("corpus_heldout_unrelated_control", heldout_item["prompt"]),
        ("paraphrase_long_without_water",
         "How do camels survive for long periods without water?"),
        ("paraphrase_long_without_drinking",
         "Why can camels go a long time without drinking water?"),
        ("paraphrase_dry_conditions",
         "What lets camels survive in dry conditions with little water?"),
        ("related_but_different", "What helps camels find water in a desert?"),
        ("unrelated_control", "What is the capital city of France?"),
    ]
    query_rows = {
        name: {"prompt": prompt, **_cleanup_components(core, prompt)}
        for name, prompt in queries
    }
    report = {
        "schema": "ziwago.ca3_pattern_completion_probe.v1",
        "purpose": "single-episode CA3 cleanup decomposition; no response decoding",
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "train_pair": {
            "line_1based": train_item["line"], "sha256": train_item["sha256"],
            "response_tokens": len(train_item["response_ids"]),
        },
        "heldout_pair": {
            "line_1based": heldout_item["line"], "sha256": heldout_item["sha256"],
        },
        "training": {key: value for key, value in training.items()
                     if key != "organism"},
        "ca3_activation": {
            "fresh_default": apical_feedback_default,
            "enabled_for_probe": bool(core.apical_feedback_enabled),
            "resolution_threshold": float(core.dendritic_plateau_readout.apical_min_resonance),
        },
        "queries": query_rows,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "training": {
            key: report["training"].get(key) for key in (
                "training_modules", "tokens_trained", "dendritic_pairs_trained",
                "hippocampal_episodes_trained", "episode_trace_registrations",
                "episode_trace_conflicts")
        },
        "queries": {name: {key: row.get(key) for key in (
            "raw_cosine_top", "sdr_drive_top", "sdr_overlap_poles",
            "cleanup_runtime_score", "cleanup_accepted",
            "production_prepared_cosine", "apical_trace_status",
            "apical_cue_available")}
            for name, row in query_rows.items()},
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

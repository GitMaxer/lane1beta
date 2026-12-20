#!/usr/bin/env python3
"""One-train-pair source ablation on a fixed held-out prefix.

The probe trains spiking, dendritic, and hippocampal paths on Dolly-15k line 3,
then scores line 4 under isolated input-context conditions with the full mesh
output vocabulary unchanged. No checkpoint is loaded or saved; this is a causal
diagnostic, not a quality benchmark or free-run generation run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_PATH = ROOT / "data" / "hf" / "dolly15k" / "databricks-dolly-15k.jsonl"

from ziwago.evaluation.mesh_source_reliability import (  # noqa: E402
    assess_source_reliability_fit,
    build_same_state_source_pairs,
)


def _select_pairs(core, count: int = 2) -> list[dict[str, Any]]:
    selected = []
    with DATA_PATH.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            instruction = str(row.get("instruction") or "").strip()
            context = str(row.get("context") or "").strip()
            response = str(row.get("response") or "").strip()
            prompt = instruction if not context else f"{instruction}\n{context}"
            prompt_ids = core.encode_text(prompt)
            response_ids = core.encode_text(response)
            if (20 <= len(prompt) <= 120 and 24 <= len(response) <= 180
                    and 4 <= len(prompt_ids) <= 64
                    and 2 <= len(response_ids) < core.dendritic_plateau_readout.max_pos):
                selected.append({
                    "line": line_number, "row": row, "prompt": prompt,
                    "response": response, "prompt_ids": prompt_ids,
                    "response_ids": response_ids,
                    "sha256": hashlib.sha256(
                        (prompt + "\n" + response).encode("utf-8")).hexdigest(),
                })
                if len(selected) == count:
                    return selected
    raise RuntimeError(f"Only {len(selected)} usable examples found; expected {count}.")


def _context_trace(core, item: dict[str, Any], *, use_tdr: bool,
                   ablation: dict[str, bool]) -> tuple[dict[str, Any], list[Any]]:
    import torch

    with core.evaluation_context():
        q_raw = core.compute_stimulus_vec64(core.encode_text(item["prompt"]))
        q_vec, _, _ = core._prepare_language_query(
            item["prompt"], q_raw, use_ngrams=False)
        rows = []
        patterns = []
        for position, target in enumerate(item["response_ids"]):
            token_ids, logits, out, _ = core._language_token_distribution(
                q_vec, item["response_ids"][:position], position,
                use_tdr=use_tdr, ablation=ablation)
            if not token_ids or not logits.numel() or int(target) not in token_ids:
                rows.append({"position": position, "gold_token_id": int(target),
                             "target_rank": None, "candidate_miss": True})
                patterns.append(None)
                continue
            target_col = token_ids.index(int(target))
            target_score = logits[target_col]
            rank = int((logits > target_score).sum().item()) + 1
            k = min(5, int(logits.numel()))
            top = torch.topk(logits, k=k).indices.tolist()
            frame = getattr(out, "mesh_activity", None)
            if frame is None and getattr(out, "zone_event_frames", ()):
                frame = out.zone_event_frames[-1].mesh_activity
            pattern = (frame.detach().float().flatten().cpu().clone()
                       if isinstance(frame, torch.Tensor) else None)
            patterns.append(pattern)
            tdr = getattr(core, "_last_tdr_report", None) or {}
            selected = {int(value) for value in tdr.get("selected_tokens", ())}
            context = dict(getattr(core, "_last_mesh_context", {}))
            rows.append({
                "position": int(position),
                "gold_token_id": int(target),
                "gold_token": core.decode_token(int(target)),
                "target_rank": rank,
                "target_nll": -float(logits.log_softmax(0)[target_col]),
                "winner_token_id": int(token_ids[int(logits.argmax())]),
                "top5_token_ids": [int(token_ids[int(index)]) for index in top],
                "target_in_tdr_address": int(target) in selected,
                "spike_count": float(out.spike_count_window.sum()),
                "mesh_pattern_norm": float(pattern.norm()) if pattern is not None else 0.0,
                "mesh_context": context,
                "tdr": {
                    key: tdr.get(key) for key in (
                        "mode", "budget", "selected_candidates", "pool_a_candidates",
                        "pool_b_candidates", "pool_c_candidates", "context_injected",
                        "context_norm", "reason") if key in tdr
                },
            })
        token_count = max(1, len(item["response_ids"]))
        ranks = [row["target_rank"] for row in rows if row.get("target_rank") is not None]
        valid_nll = [float(row["target_nll"]) for row in rows
                     if row.get("target_nll") is not None]
        summary = {
            "use_tdr": bool(use_tdr),
            "ablation": dict(ablation),
            "mean_nll_on_covered_targets": (
                sum(valid_nll) / len(valid_nll) if valid_nll else None),
            "target_coverage": len(ranks) / token_count,
            "top1_accuracy": sum(int(rank == 1) for rank in ranks) / token_count,
            "top5_accuracy": sum(int(rank is not None and rank <= 5) for rank in ranks) / token_count,
            "candidate_misses": sum(bool(row.get("candidate_miss")) for row in rows),
            "first_candidate_miss_position": next(
                (int(row["position"]) for row in rows
                 if row.get("candidate_miss")), None),
            "first_wrong_position": next(
                (int(row["position"]) for row in rows
                 if row.get("target_rank") not in (None, 1)), None),
            "first_wrong_rank": next(
                (int(row["target_rank"]) for row in rows
                 if row.get("target_rank") not in (None, 1)), None),
            "target_address_hits": sum(bool(row.get("target_in_tdr_address")) for row in rows),
            "target_address_steps": sum("target_in_tdr_address" in row for row in rows),
            "rows": rows,
        }
        return summary, patterns


def _pattern_deltas(reference: list[Any], candidate: list[Any]) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    cosines, deltas = [], []
    for first, second in zip(reference, candidate):
        if first is None or second is None or first.shape != second.shape:
            continue
        cosines.append(float(F.cosine_similarity(first, second, dim=0, eps=1e-12)))
        deltas.append(float((first - second).norm()))
    return {
        "comparable_steps": len(cosines),
        "mean_mesh_pattern_cosine_to_mesh_only": (
            sum(cosines) / len(cosines) if cosines else None),
        "mean_mesh_pattern_l2_delta_from_mesh_only": (
            sum(deltas) / len(deltas) if deltas else None),
    }


def _ca3_query_match(core, prompt: str) -> dict[str, Any]:
    """Compare stored raw-key and production-prepared query against CA3 poles."""
    import torch
    import torch.nn.functional as F

    with core.evaluation_context():
        raw = core.compute_stimulus_vec64(core.encode_text(prompt))
        prepared, _, _ = core._prepare_language_query(
            prompt, raw, use_ngrams=False)
        ro = core.dendritic_plateau_readout
        poles = ro.w_ca3_attractors
        if poles.shape[0]:
            raw_max = float((poles @ F.normalize(raw.detach().float(), p=2, dim=0)).max())
            prepared_max = float((poles @ F.normalize(
                prepared.detach().float(), p=2, dim=0)).max())
        else:
            raw_max = prepared_max = 0.0
        pole_idx, resonance = ro.resolve_episode_pole(prepared)
        trace_status = (ro.episode_trace_status(pole_idx) if pole_idx is not None else
                        "no_poles" if poles.shape[0] == 0 else
                        "below_resonance_threshold")
        return {
            "raw_key_max_cosine": raw_max,
            "prepared_query_max_cosine": prepared_max,
            "resolved_pole_idx": pole_idx,
            "resolved_resonance": float(resonance),
            "trace_status": trace_status,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_contextual_v2_p3_context_ablation_20261126.json")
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
        raise RuntimeError("P3 context probe must start without a checkpoint.")

    train_item, heldout_item = _select_pairs(core)
    loop = core.spiking_language_loop
    loop.ensure_tokens(sorted(core._id_to_token_raw))
    pair = TokenizedDialogPair(
        source_dataset="dolly15k_p3_context_ablation",
        stimulus_ids=list(train_item["prompt_ids"]),
        response_ids=list(train_item["response_ids"]),
        quality_reward_hint=1.0, split="train")
    training = core.train_wave_with_neuromodulator_reward(
        [pair], wave_idx=1, training_modules=["spiking", "dendritic", "hippocampus"])

    apical_feedback_fresh_default = bool(
        getattr(core, "apical_feedback_enabled", False))
    ro = core.dendritic_plateau_readout
    ca3_memory_probe = {
        "pole_count": int(ro.w_ca3_attractors.shape[0]),
        "trace_rows": int(ro.w_episode_trace_len.numel()),
        "unique_trace_rows": int((ro.w_episode_trace_len > 0).sum()),
        "ambiguous_trace_rows": int((ro.w_episode_trace_len < 0).sum()),
        "resolution_threshold": float(ro.apical_min_resonance),
        "train_prompt": _ca3_query_match(core, train_item["prompt"]),
        "heldout_prompt": _ca3_query_match(core, heldout_item["prompt"]),
    }

    # Do not seed the address bank with held-out response labels. TDR can only
    # address columns produced by the training pair and normal prompt path.

    no_readout = {"readout_core": True, "readout_swr": True,
                  "readout_bank": True}
    isolated_base = {"hippo_pool": True, "ba44": True, "ca3": True}
    conditions = {
        "mesh_only": {
            "use_tdr": False,
            "ablation": {**no_readout, "hippo_pool": True,
                         "ba44": True, "ca3": True},
        },
        "readout_only": {
            "use_tdr": False,
            "ablation": {**isolated_base},
        },
        "tdr_only": {
            "use_tdr": True,
            "ablation": {**no_readout, **isolated_base},
        },
        "episodic_only": {
            "use_tdr": False,
            "ablation": {**no_readout, "ba44": True, "ca3": True},
        },
        "ca3_only": {
            "use_tdr": False,
            "ablation": {**no_readout, "hippo_pool": True, "ba44": True},
        },
        "all_context_sources": {
            "use_tdr": True,
            "ablation": {},
        },
    }
    results = {}
    patterns = {}
    for name, condition in conditions.items():
        results[name], patterns[name] = _context_trace(
            core, heldout_item, use_tdr=condition["use_tdr"],
            ablation=condition["ablation"])

    pattern_comparisons = {
        name: _pattern_deltas(patterns["mesh_only"], patterns[name])
        for name in conditions if name != "mesh_only"
    }
    reliability_group_id = "pair:" + train_item["sha256"][:16] + ":" + heldout_item["sha256"][:16]
    reliability_pairs = build_same_state_source_pairs(
        {"state_control": (
             "Each condition restores the same initial dynamic state and RNG, then "
             "runs a full gold-prefix trajectory with recurrent state divergence."),
         "intervention_scope": "source_specific_teacher_forced_trajectory",
         "same_target_state_before_scoring": False,
         "conditions": results},
        prompt_group_id=reliability_group_id,
        group_identity="pair_proxy_not_semantic_family")
    reliability_readiness = assess_source_reliability_fit(reliability_pairs)
    training_summary = {key: value for key, value in training.items()
                        if key not in {"organism"}}
    report = {
        "schema": "ziwago.mesh_contextual_v2_p3_context_ablation.v3",
        "purpose": "fixed-prefix source-isolated trajectory trace; not generation quality",
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "source_path": str(DATA_PATH.relative_to(ROOT)),
        "train_pair": {
            "line_1based": train_item["line"], "sha256": train_item["sha256"],
            "prompt_tokens": len(train_item["prompt_ids"]),
            "response_tokens": len(train_item["response_ids"]),
        },
        "heldout_pair": {
            "line_1based": heldout_item["line"], "sha256": heldout_item["sha256"],
            "prompt_tokens": len(heldout_item["prompt_ids"]),
            "response_tokens": len(heldout_item["response_ids"]),
        },
        "vocabularies": {
            "mesh_decoder_tokens": len(loop.token_ids),
            "tokenizer_vocab": len(core._id_to_token_raw),
            "readout_context_columns": len(core.dendritic_plateau_readout.col_to_tok),
            "heldout_response_labels_seeded_into_readout": False,
        },
        "training": training_summary,
        "ca3_activation": {
            "fresh_runtime_default": apical_feedback_fresh_default,
            "enabled_for_source_isolation": apical_feedback_fresh_default,
            "probe_override": False,
        },
        "ca3_memory_probe": ca3_memory_probe,
        "intervention_scope": "source_specific_teacher_forced_trajectory",
        "same_initial_state_per_condition": True,
        "same_target_state_before_scoring": False,
        "state_control": (
            "Each condition uses evaluation_context and restores the same initial "
            "state/RNG after its trace; target-step states diverge during the trace."
        ),
        "conditions": results,
        "mesh_pattern_comparisons": pattern_comparisons,
        "source_reliability_pairs": reliability_pairs,
        "source_reliability_fit_readiness": reliability_readiness,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "vocabularies": report["vocabularies"],
        "training": {
            key: training_summary.get(key) for key in (
                "pairs", "tokens_trained", "throughput_tok_per_sec", "elapsed_sec",
                "spiking_token_updates", "spiking_neural_spike_tokens",
                "synaptic_mesh_update_norm_sum", "physiology_blocked_pairs")
        },
        "condition_summary": {
            name: {key: value.get(key) for key in (
                "mean_nll_on_covered_targets", "target_coverage",
                "top1_accuracy", "top5_accuracy",
                "candidate_misses", "first_candidate_miss_position",
                "first_wrong_position", "first_wrong_rank",
                "target_address_hits", "target_address_steps")}
            for name, value in results.items()
        },
        "mesh_pattern_comparisons": pattern_comparisons,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

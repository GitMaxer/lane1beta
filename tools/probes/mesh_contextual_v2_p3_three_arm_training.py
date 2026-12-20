#!/usr/bin/env python3
"""Small three-arm comparison of spiking and hippocampal learning scopes.

Each arm starts from a fresh organism with the same seed, the same three
paraphrase variants of one Dolly-15k fact, and the same two ordinary chat
queries. This is a controlled wiring/credit diagnostic, not a corpus benchmark.
Run through tools/limited_run.py.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRAIN_EXAMPLES = [
    {
        "prompt": "Why can camels survive for long without water?",
        "response": "Camels store fat in their humps and use it as an energy reserve. Their bodies also conserve water efficiently.",
        "source_note": "Dolly-15k line 3 fact, concise paraphrase",
    },
    {
        "prompt": "How do camels endure long dry periods?",
        "response": "A camel can draw energy from fat stored in its hump, while its body reduces water loss.",
        "source_note": "paraphrase variation of Dolly-15k line 3 fact",
    },
    {
        "prompt": "What helps camels go for a long time between water sources?",
        "response": "Stored hump fat provides energy, and water-conserving adaptations help camels endure dry conditions.",
        "source_note": "paraphrase variation of Dolly-15k line 3 fact",
    },
]

EVAL_PROMPTS = [
    {
        "id": "familiar_surface",
        "prompt": "Why can camels survive for long without water?",
    },
    {
        "id": "new_formulation",
        "prompt": "Why do camels last so long during dry periods?",
    },
]

ARM_SCOPES = {
    "spiking_only": ["spiking"],
    "hippocampus_only": ["hippocampus"],
    "joint": ["spiking", "hippocampus"],
}


def _trace_summary(answer: dict[str, Any], core) -> dict[str, Any]:
    trace = []
    for row in answer.get("token_evidence_trace", []):
        if not isinstance(row, dict):
            continue
        tdr = dict(row.get("tdr") or {})
        context = dict(row.get("context") or {})
        retrieval = dict(tdr.get("pool_c_retrieval") or {})
        comparisons = retrieval.get("episode_comparisons") or []
        winner = row.get("winner")
        trace.append({
            "position": row.get("position"),
            "winner_token_id": winner,
            "winner_surface": core.decode_token(int(winner)) if winner is not None else None,
            "spike_count": row.get("spike_count"),
            "memory_context_tokens": row.get("memory_context_tokens"),
            "memory_context_norm": row.get("memory_context_norm"),
            "mesh_context": {
                key: context.get(key) for key in (
                    "readout_norm", "episodic_norm", "tdr_norm", "ca3_norm",
                    "ca3_resonance", "input_sources") if key in context
            },
            "tdr": {
                key: tdr.get(key) for key in (
                    "mode", "selected_candidates", "pool_a_candidates",
                    "pool_b_candidates", "pool_c_candidates", "context_injected",
                    "context_norm") if key in tdr
            },
            "retrieval": {
                "status": retrieval.get("status"),
                "recalled_episode_ids": retrieval.get("recalled_episode_ids"),
                "positive_vote_count": retrieval.get("positive_vote_count"),
                "prefix_recovery_payload_count": retrieval.get("prefix_recovery_payload_count"),
                "comparisons": [{
                    key: comparison.get(key) for key in (
                        "ca3_pattern_source", "ca3_match", "query_match", "strength",
                        "prefix_mismatch_count", "prefix_recovery_gain", "status")
                    if key in comparison
                } for comparison in comparisons if isinstance(comparison, dict)],
            },
            "mesh_event_frames": list(row.get("mesh_event_frames") or []),
        })
    active = [row for row in trace if float(row.get("spike_count") or 0.0) > 0.0]
    episodic = [row for row in trace
                if float((row.get("mesh_context") or {}).get("episodic_norm") or 0.0) > 0.0]
    pool_c = [row for row in trace
              if int((row.get("tdr") or {}).get("pool_c_candidates") or 0) > 0]
    return {
        "generation_route": answer.get("generation_route"),
        "main_beam_entered": answer.get("main_beam_entered"),
        "main_beam_tokens": answer.get("main_beam_tokens"),
        "generation_finish_reason": answer.get("generation_finish_reason"),
        "fallback_used": answer.get("fallback_used"),
        "grounding_enforced": (answer.get("generation_verification") or {}).get("enforced"),
        "grounded": answer.get("grounded"),
        "response": answer.get("pure_weight_generated_response"),
        "latency_ms": answer.get("latency_ms"),
        "token_trace_count": len(trace),
        "nonzero_spike_tokens": len(active),
        "episodic_context_tokens": len(episodic),
        "pool_c_active_tokens": len(pool_c),
        "token_trace": trace,
    }


def _capture_first_mesh_distribution(core, expected_first_tokens: dict[str, int]):
    """Capture the raw full-vocabulary mesh distribution before first choice."""
    original = core._language_token_distribution
    captures = []

    def wrapped(q_vec, prefix, pos, *args, **kwargs):
        result = original(q_vec, prefix, pos, *args, **kwargs)
        if not prefix and not captures:
            token_ids, logits = result[0], result[1]
            order = logits.detach().float().argsort(descending=True)
            rank_by_id = {int(token_ids[int(index)]): rank
                          for rank, index in enumerate(order.tolist(), start=1)}
            top = []
            for index in order[:12].tolist():
                token_id = int(token_ids[int(index)])
                top.append({
                    "rank": len(top) + 1,
                    "token_id": token_id,
                    "surface": core.decode_token(token_id),
                    "raw_mesh_score": float(logits[int(index)]),
                })
            targets = {}
            for label, token_id in expected_first_tokens.items():
                token_id = int(token_id)
                rank = rank_by_id.get(token_id)
                score = None
                if rank is not None:
                    score = float(logits[token_ids.index(token_id)])
                targets[label] = {
                    "token_id": token_id,
                    "surface": core.decode_token(token_id),
                    "rank": rank,
                    "raw_mesh_score": score,
                }
            captures.append({
                "position": int(pos),
                "prefix_length": len(prefix),
                "candidate_count": len(token_ids),
                "top_candidates": top,
                "expected_first_targets": targets,
            })
        return result

    core._language_token_distribution = wrapped
    return captures


def _teacher_forced_first_target(core, prompt: str, target_id: int) -> dict[str, Any]:
    target_text = core.decode_tokens([int(target_id)])
    encoded = core.encode_text(target_text)
    if encoded != [int(target_id)]:
        raise RuntimeError(
            f"First target BPE did not round-trip: {target_id} -> {target_text!r} -> {encoded}")
    result = core.teacher_forced_likelihood(prompt, target_text, top_k=12)
    if not result.get("available") or not result.get("token_rank_trace"):
        return {"available": False, "reason": result.get("reason", "missing first-token trace")}
    first = result["token_rank_trace"][0]
    return {
        "available": True,
        "prompt": prompt,
        "target_id": int(target_id),
        "target_surface": first.get("gold_token"),
        "target_rank": first.get("target_rank_in_evaluated_distribution"),
        "target_logit": first.get("target_logit"),
        "first_token_nll": result.get("nll_sum"),
        "candidate_count": first.get("candidate_count"),
        "top5_ids": first.get("top5_token_ids"),
        "top5_surfaces": first.get("top5_tokens"),
        "winner_id": (result.get("predicted_token_ids") or [None])[0],
        "winner_surface": (
            core.decode_token(int(result["predicted_token_ids"][0]))
            if result.get("predicted_token_ids") and result["predicted_token_ids"][0] is not None
            else None),
        "decoder_mode": first.get("decoder_mode"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_contextual_v2_p3_three_arm_training_20261126.json")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()

    import torch
    from ziwago.app.data import TokenizedDialogPair
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    torch.set_num_threads(4)
    train_hash = hashlib.sha256(json.dumps(
        TRAIN_EXAMPLES, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    reports = {}
    started = time.perf_counter()
    for arm_name, modules in ARM_SCOPES.items():
        assistant = ZiwagoBiologicalSNNAssistant(
            root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
            seed=args.seed, auto_load_checkpoint=False, runtime_version=20)
        core = assistant.organism
        if assistant.loaded_checkpoint_info:
            raise RuntimeError(f"{arm_name}: expected a fresh no-checkpoint organism")

        loop = core.spiking_language_loop
        loop.ensure_tokens(sorted(core._id_to_token_raw))
        pairs = []
        target_ids_for_address_bank = set()
        for item in TRAIN_EXAMPLES:
            prompt_ids = core.encode_text(item["prompt"])
            response_ids = core.encode_text(item["response"])
            if (not prompt_ids or len(response_ids) < 2
                    or len(response_ids) >= core.dendritic_plateau_readout.max_pos):
                raise RuntimeError(f"Invalid microset lengths for {item['prompt']!r}")
            target_ids_for_address_bank.update(response_ids)
            pairs.append(TokenizedDialogPair(
                source_dataset="dolly15k_line3_paraphrase_microset",
                stimulus_ids=list(prompt_ids), response_ids=list(response_ids),
                quality_reward_hint=1.0, split="train"))

        # Equalize the readout address vocabulary across arms using training
        # labels only. No evaluation response tokens are inserted.
        for token_id in sorted(target_ids_for_address_bank | {core.eos_token_id}):
            core.dendritic_plateau_readout._ensure_token_col(int(token_id))

        first_target_id = int(pairs[0].response_ids[0])
        first_prompt = TRAIN_EXAMPLES[0]["prompt"]
        first_target_before = _teacher_forced_first_target(
            core, first_prompt, first_target_id)
        projector_before = loop.w_projector.detach().float().clone()
        temporal_encoder_before = loop.temporal_encoder.detach().float().clone()

        training = core.train_wave_with_neuromodulator_reward(
            pairs, wave_idx=1, training_modules=modules)
        first_target_after = _teacher_forced_first_target(
            core, first_prompt, first_target_id)
        projector_after = loop.w_projector.detach().float()
        temporal_encoder_after = loop.temporal_encoder.detach().float()
        local_credit = {
            "teacher_forced_first_target_before": first_target_before,
            "teacher_forced_first_target_after": first_target_after,
            "target_rank_delta_after_minus_before": (
                (first_target_after.get("target_rank") - first_target_before.get("target_rank"))
                if first_target_before.get("available") and first_target_after.get("available") else None),
            "first_token_nll_delta_after_minus_before": (
                (first_target_after.get("first_token_nll") - first_target_before.get("first_token_nll"))
                if first_target_before.get("available") and first_target_after.get("available") else None),
            "w_projector_norm_before": float(projector_before.norm()),
            "w_projector_norm_after": float(projector_after.norm()),
            "w_projector_delta_norm": float((projector_after - projector_before).norm()),
            "temporal_encoder_norm_before": float(temporal_encoder_before.norm()),
            "temporal_encoder_norm_after": float(temporal_encoder_after.norm()),
            "temporal_encoder_delta_norm": float((temporal_encoder_after - temporal_encoder_before).norm()),
            "synaptic_mesh_update_norm_sum": training.get("synaptic_mesh_update_norm_sum"),
            "spiking_token_updates": training.get("spiking_token_updates"),
        }
        training_summary = {key: training.get(key) for key in (
            "training_modules", "pairs", "tokens_trained", "spiking_token_updates",
            "spiking_neural_spike_tokens", "spiking_feature_nonzero_tokens",
            "synaptic_mesh_update_norm_sum", "hippocampal_episode_store_attempts",
            "hippocampal_episodes_trained", "module_updates",
            "physiology_blocked_pairs", "throughput_tok_per_sec", "elapsed_sec")
            if key in training}
        examples = [{
            "prompt": item["prompt"], "response": item["response"],
            "source_note": item["source_note"],
            "prompt_tokens": len(core.encode_text(item["prompt"])),
            "response_tokens": len(core.encode_text(item["response"])),
        } for item in TRAIN_EXAMPLES]
        eval_results = {}
        expected_first_tokens = {
            f"train_example_{index + 1}": core.encode_text(item["response"])[0]
            for index, item in enumerate(TRAIN_EXAMPLES)
        }
        for query in EVAL_PROMPTS:
            first_distribution = _capture_first_mesh_distribution(core, expected_first_tokens)
            answer = assistant.chat(query["prompt"], max_tokens=args.max_tokens)
            eval_results[query["id"]] = {
                "prompt": query["prompt"],
                "first_mesh_distribution": first_distribution[0] if first_distribution else None,
                **_trace_summary(answer, core),
            }
        reports[arm_name] = {
            "training_scope": list(modules),
            "training": training_summary,
            "first_target_local_credit": local_credit,
            "training_examples": examples,
            "address_bank_columns": len(core.dendritic_plateau_readout.col_to_tok),
            "mesh_decoder_vocabulary": len(loop.token_ids),
            "evaluations": eval_results,
        }
        del assistant, core, loop, pairs
        gc.collect()

    report = {
        "schema": "ziwago.mesh_contextual_v2_p3_three_arm_training.v1",
        "purpose": "same-data fresh-organism comparison of spiking-only, hippocampus-only, and joint learning; not a benchmark",
        "checkpoint_loaded": False,
        "seed_per_arm": int(args.seed),
        "training_microset_origin": "one Dolly-15k camel fact (line 3) plus two controlled surface paraphrases",
        "training_microset_sha256": train_hash,
        "heldout_queries_are_identical_across_arms": True,
        "heldout_queries": EVAL_PROMPTS,
        "max_tokens": int(args.max_tokens),
        "arms": reports,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    compact = {
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "microset_sha256": train_hash,
        "arms": {
            name: {
                "training": arm["training"],
                "evaluations": {
                    key: {field: value.get(field) for field in (
                        "generation_route", "main_beam_tokens", "response",
                        "nonzero_spike_tokens", "episodic_context_tokens",
                        "pool_c_active_tokens", "fallback_used", "grounded")}
                    for key, value in arm["evaluations"].items()
                },
            } for name, arm in reports.items()
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

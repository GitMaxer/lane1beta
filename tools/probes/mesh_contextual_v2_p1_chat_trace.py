#!/usr/bin/env python3
"""Train one fresh mesh pair, then trace an ordinary chat() response.

This is a bounded live-route diagnostic, not a quality benchmark. It records
the actual assistant route and per-token mesh/memory/TDR evidence after a
single local spiking training pair. It also captures the unmodified first-step
decoder distribution for EOS-versus-target diagnosis. Run under
tools/limited_run.py.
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


def _select_pair(core) -> dict[str, Any]:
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
                return {
                    "line": line_number, "row": row, "prompt": prompt,
                    "response": response, "prompt_ids": prompt_ids,
                    "response_ids": response_ids,
                    "sha256": hashlib.sha256(
                        (prompt + "\n" + response).encode("utf-8")).hexdigest(),
                }
    raise RuntimeError("No short Dolly-15k pair found under the P1 trace limits.")


def _trace_row(row: dict[str, Any], core) -> dict[str, Any]:
    tdr = dict(row.get("tdr") or {})
    context = dict(row.get("context") or {})
    winner = row.get("winner")
    event_frames = [frame for frame in row.get("mesh_event_frames", ())
                    if isinstance(frame, dict)]
    return {
        "position": row.get("position"),
        "prefix_token_ids": row.get("prefix"),
        "winner_token_id": winner,
        "winner_surface": core.decode_token(int(winner)) if winner is not None else None,
        "spike_count": row.get("spike_count"),
        "candidate_count": row.get("candidate_count"),
        "learned_vocabulary_count": row.get("learned_vocabulary_count"),
        "recall_status": row.get("recall"),
        "memory_context_tokens": row.get("memory_context_tokens"),
        "memory_context_norm": row.get("memory_context_norm"),
        "mesh_tick_evidence": [{
            "tick_id": frame.get("tick_id"),
            "active_zone_ids": frame.get("active_zone_ids"),
            "zone_channels": frame.get("zone_channels"),
            "global_chemistry": frame.get("global_chemistry"),
            "mesh_phasic_da_enabled": frame.get("mesh_phasic_da_enabled"),
            "synaptic_mesh": frame.get("synaptic_mesh"),
        } for frame in event_frames],
        "mesh_context": {
            key: context.get(key) for key in (
                "readout_norm", "readout_context_candidates", "mesh_decoder_vocabulary",
                "episodic_norm", "tdr_norm", "ca3_norm", "ca3_resonance", "input_sources")
            if key in context
        },
        "tdr": {
            key: tdr.get(key) for key in (
                "mode", "budget", "selected_candidates", "pool_a_candidates",
                "pool_b_candidates", "pool_c_candidates", "context_injected",
                "context_norm", "pool_c_retrieval", "reason") if key in tdr
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_contextual_v2_p1_chat_trace_20261126.json")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--train-hippocampus", action="store_true",
                        help="also enable the local hippocampus episode-write scope")
    parser.add_argument("--first-step-only", action="store_true",
                        help="run production query preparation and exactly one decoder step; skip beam/VTE")
    args = parser.parse_args()

    import torch
    from ziwago.app.data import TokenizedDialogPair
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    # Keep temporary CPU workspaces small on the shared development machine.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=None, workers=1, cpu_threads=1,
        seed=args.seed, auto_load_checkpoint=False, runtime_version=20)
    core = assistant.organism
    if assistant.loaded_checkpoint_info:
        raise RuntimeError("P1 live chat trace must start without a checkpoint.")
    architecture_id = str(core.spiking_language_loop.architecture_id)
    expected_architecture = "mesh-contextual-v3-mesh-vector-256-rate-profile"
    if architecture_id != expected_architecture:
        raise RuntimeError(
            f"P1 trace expected {expected_architecture!r}, got {architecture_id!r}")

    item = _select_pair(core)
    loop = core.spiking_language_loop
    loop.ensure_tokens(sorted(core._id_to_token_raw))
    pair = TokenizedDialogPair(
        source_dataset="dolly15k_p1_chat_trace",
        stimulus_ids=list(item["prompt_ids"]),
        response_ids=list(item["response_ids"]),
        quality_reward_hint=1.0, split="train")
    training_modules = ["spiking"]
    if args.train_hippocampus:
        training_modules.append("hippocampus")
    training = core.train_wave_with_neuromodulator_reward(
        [pair], wave_idx=1, training_modules=training_modules)

    # Read-only observer around the production decoder call. It captures raw
    # Mesh logits before beam selection, without changing scores or state.
    first_step_distributions: list[dict[str, Any]] = []
    original_distribution = core._language_token_distribution
    target_first_id = int(item["response_ids"][0]) if item["response_ids"] else None
    eos_id = int(core.eos_token_id)

    def observe_distribution(q_vec, prefix, pos, *method_args, **method_kwargs):
        result = original_distribution(q_vec, prefix, pos, *method_args, **method_kwargs)
        token_ids, logits = result[0], result[1]
        if int(pos) == 0 and not prefix and not first_step_distributions and logits.numel():
            logits_f = logits.detach().float()
            probabilities = torch.softmax(logits_f, dim=0)
            sorted_indices = torch.argsort(logits_f, descending=True).tolist()
            token_rank = {int(token_ids[i]): rank + 1
                          for rank, i in enumerate(sorted_indices)}
            token_index = {int(token): i for i, token in enumerate(token_ids)}

            def score_for(token_id: int | None, field: str) -> float | None:
                index = token_index.get(token_id) if token_id is not None else None
                if index is None:
                    return None
                values = logits_f if field == "logit" else probabilities
                return float(values[index].item())

            top = []
            for index in sorted_indices[:20]:
                token_id = int(token_ids[index])
                top.append({
                    "rank": len(top) + 1,
                    "token_id": token_id,
                    "surface": core.decode_token(token_id),
                    "logit": float(logits_f[index].item()),
                    "probability": float(probabilities[index].item()),
                })
            eos_index = token_index.get(eos_id)
            target_index = token_index.get(target_first_id) if target_first_id is not None else None
            first_step_distributions.append({
                "position": int(pos),
                "prefix_token_ids": list(prefix),
                "candidate_count": len(token_ids),
                "eos_token_id": eos_id,
                "eos_rank": token_rank.get(eos_id),
                "eos_logit": score_for(eos_id, "logit"),
                "eos_probability": score_for(eos_id, "probability"),
                "target_first_token_id": target_first_id,
                "target_first_token_surface": (
                    core.decode_token(target_first_id) if target_first_id is not None else None),
                "target_rank": token_rank.get(target_first_id) if target_first_id is not None else None,
                "target_logit": score_for(target_first_id, "logit"),
                "target_probability": score_for(target_first_id, "probability"),
                "eos_minus_target_logit": (
                    float((logits_f[eos_index] - logits_f[target_index]).item())
                    if eos_index is not None and target_index is not None else None),
                "top20": top,
            })
            if args.first_step_only:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps({
                    "schema": "ziwago.mesh_v3_first_step_decoder_snapshot.partial.v1",
                    "architecture_id": architecture_id,
                    "checkpoint_loaded": False,
                    "trained_state_scope": "fresh_in_memory_one_pair",
                    "seed": int(args.seed),
                    "source_sha256": item["sha256"],
                    "first_step_decoder_distribution": first_step_distributions,
                }, indent=2, ensure_ascii=False), encoding="utf-8")
        return result

    core._language_token_distribution = observe_distribution

    if args.first_step_only:
        # Match pure_neural_generate_response's query preparation and first
        # decoder input, but skip beam branch snapshots and VTE after that step.
        prompt = item["prompt"]
        core.last_cortical_trajectory_trace = []
        core.last_ba44_syntax_trace = []
        core.last_token_evidence_trace = []
        core.spiking_language_loop.last_spike_raster = torch.empty(
            (0, core.moe_cortex.n_columns))
        prompt_ids = core.encode_text(prompt)
        q_raw_vec = core.compute_stimulus_vec64(prompt_ids)
        bindings = core.role_filler_binder.extract_slot_bindings(prompt)
        discoveries = assistant.genesis.emergent_ontology.discover_emergent_role_bindings(prompt)
        bindings.update({canonical: filler for canonical, (filler, _) in discoveries.items()})
        q_vec, clause_poles, _ = core._prepare_language_query(
            prompt, q_raw_vec, use_ngrams=False, enable_multi_hop=False,
            role_filler_bindings=bindings, fast=True)
        l5_vec = torch.nn.functional.normalize(torch.roll(q_vec, shifts=1, dims=-1), p=2, dim=-1)
        core.son_column.reset_for_new_stimulus(q_vec, initial_epistemic_drive=1.0)
        mesh_query = q_vec
        if len(clause_poles) > 1:
            mesh_query = torch.nn.functional.normalize(torch.stack([
                torch.nn.functional.normalize(pole.to(q_vec), p=2, dim=0)
                for pole in clause_poles
            ], dim=0).sum(dim=0), p=2, dim=0)
        core._language_token_distribution(mesh_query, [], 0)
        answer = {
            "generation_route": "direct_first_step_only",
            "main_beam_entered": False,
            "main_beam_tokens": 0,
            "generated_tokens_count": None,
            "generation_finish_reason": "beam_and_vte_not_run",
            "stopped_naturally_by_son_eos": False,
            "stopped_by_learned_eos": None,
            "fallback_used": False,
            "generation_verification": {"enforced": False, "role": "not_run"},
            "grounded": None,
            "pure_weight_generated_response": None,
            "latency_ms": None,
        }
    else:
        # Ordinary assistant entry point. The prompt is the locally trained example;
        # the output remains free-run and no answer text is supplied to the decoder.
        answer = assistant.chat(item["prompt"], max_tokens=args.max_tokens)
    rows = [_trace_row(row, core) for row in answer.get("token_evidence_trace", [])
            if isinstance(row, dict)]
    report = {
        "schema": ("ziwago.mesh_v3_first_step_decoder_diagnostic.v1" if args.first_step_only
                   else "ziwago.mesh_v3_trained_state_chat_trace.v1"),
        "purpose": ("one production-aligned first Mesh decoder step after one bounded local training pair; beam/VTE skipped"
                    if args.first_step_only else
                    "ordinary chat route after one bounded local mesh training pair; not a checkpoint or quality benchmark"),
        "architecture_id": architecture_id,
        "checkpoint_loaded": False,
        "training_performed": True,
        "trained_state_scope": "fresh_in_memory_one_pair",
        "seed": int(args.seed),
        "source": {
            "path": str(DATA_PATH.relative_to(ROOT)),
            "line_1based": item["line"],
            "sha256": item["sha256"],
            "prompt": item["prompt"],
            "target_response": item["response"],
            "target_response_is_not_given_to_generation": True,
        },
        "training": {
            key: training.get(key) for key in (
                "training_modules", "pairs", "tokens_trained", "tokens",
                "spiking_token_updates", "spiking_neural_spike_tokens",
                "spiking_feature_nonzero_tokens", "synaptic_mesh_update_norm_sum",
                "hippocampal_episode_store_attempts", "hippocampal_episodes_trained",
                "module_updates",
                "throughput_tok_per_sec", "elapsed_sec", "physiology_blocked_pairs")
            if key in training
        },
        "chat": {
            "max_tokens": int(args.max_tokens),
            "generation_route": answer.get("generation_route"),
            "main_beam_entered": answer.get("main_beam_entered"),
            "main_beam_tokens": answer.get("main_beam_tokens"),
            "generated_tokens_count": answer.get("generated_tokens_count"),
            "generation_finish_reason": answer.get("generation_finish_reason"),
            "stopped_naturally_by_son_eos": answer.get("stopped_naturally_by_son_eos"),
            "stopped_by_learned_eos": answer.get("stopped_by_learned_eos"),
            "fallback_used": answer.get("fallback_used"),
            "grounding_enforced": (answer.get("generation_verification") or {}).get("enforced"),
            "grounding_role": (answer.get("generation_verification") or {}).get("role"),
            "grounded": answer.get("grounded"),
            "response": answer.get("pure_weight_generated_response"),
            "latency_ms": answer.get("latency_ms"),
            "token_trace_count": len(rows),
            "token_trace": rows,
            "first_step_decoder_distribution": first_step_distributions,
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "training": report["training"],
        "chat": {key: value for key, value in report["chat"].items()
                 if key != "token_trace"},
        "trace_summary": [{key: row.get(key) for key in (
            "position", "winner_token_id", "winner_surface", "spike_count",
            "memory_context_norm", "mesh_context", "tdr")}
            for row in rows],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

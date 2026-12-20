#!/usr/bin/env python3
"""Matched normal-chat probe for the NE→Mesh local-surprise pathway.

One checkpoint-free organism is locally trained on one short language pair.
The ordinary assistant ``chat()`` route is then run twice from the same
post-training runtime snapshot and RNG state, changing only the runtime
``mesh_ne_surprise_gain_enabled`` switch. Run via ``tools/limited_run.py``.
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
                    "line": line_number, "prompt": prompt, "response": response,
                    "prompt_ids": prompt_ids, "response_ids": response_ids,
                    "sha256": hashlib.sha256(
                        (prompt + "\n" + response).encode("utf-8")).hexdigest(),
                }
    raise RuntimeError("No short Dolly-15k pair found under the matched probe limits.")


def _summarize_token_trace(rows: list[dict[str, Any]], core) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        events = []
        for frame in row.get("mesh_event_frames", []):
            channels = frame.get("zone_channels", [])
            winners = sorted(
                (channel for channel in channels if channel.get("mesh_winner_fraction", 0.0) > 0.0),
                key=lambda channel: (-float(channel.get("mesh_winner_fraction", 0.0)),
                                     int(channel.get("zone_id", -1))),
            )
            events.append({
                "tick_id": frame.get("tick_id"),
                "active_zone_ids": frame.get("active_zone_ids", []),
                "ne": (frame.get("global_chemistry") or {}).get("ne"),
                "mesh_output_norm": (frame.get("synaptic_mesh") or {}).get("output_pattern_norm"),
                "winning_zones": [{
                    "zone_id": int(channel.get("zone_id", -1)),
                    "fraction": float(channel.get("mesh_winner_fraction", 0.0)),
                    "prediction_error": float(channel.get("prediction_error", 0.0)),
                    "ne_gain": float(channel.get("mesh_ne_surprise_gain", 1.0)),
                } for channel in winners[:3]],
                "zone_gains": [{
                    "zone_id": int(channel.get("zone_id", -1)),
                    "active": bool(channel.get("active", False)),
                    "prediction_error": float(channel.get("prediction_error", 0.0)),
                    "ne_gain": float(channel.get("mesh_ne_surprise_gain", 1.0)),
                    "winner_fraction": float(channel.get("mesh_winner_fraction", 0.0)),
                } for channel in channels],
            })
        winner = row.get("winner")
        result.append({
            "position": row.get("position"),
            "prefix_token_ids": row.get("prefix", []),
            "winner_token_id": winner,
            "winner_surface": core.decode_token(int(winner)) if winner is not None else None,
            "candidate_count": row.get("candidate_count"),
            "spike_count": row.get("spike_count"),
            "decoder_stats": dict((row.get("channels") or {}).get("mesh_decoder", {})),
            "events": events,
        })
    return result


def _run_arm(assistant, prompt: str, max_tokens: int, enabled: bool) -> dict[str, Any]:
    core = assistant.organism
    # Set before entering evaluation_context, so its entry snapshot and both
    # generated branches agree on every state field except the explicit switch.
    core.mesh_ne_surprise_gain_enabled = bool(enabled)
    started = time.perf_counter()
    with assistant.evaluation_context():
        answer = assistant.chat(prompt, max_tokens=max_tokens)
    trace = [row for row in answer.get("token_evidence_trace", [])
             if isinstance(row, dict)]
    return {
        "enabled": bool(enabled),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "chat": {
            "generation_route": answer.get("generation_route"),
            "main_beam_entered": answer.get("main_beam_entered"),
            "main_beam_tokens": answer.get("main_beam_tokens"),
            "generated_tokens_count": answer.get("generated_tokens_count"),
            "finish_reason": answer.get("generation_finish_reason"),
            "learned_eos": answer.get("stopped_by_learned_eos"),
            "grounded": answer.get("grounded"),
            "response": answer.get("pure_weight_generated_response"),
            "latency_ms": answer.get("latency_ms"),
        },
        "token_trace": _summarize_token_trace(trace, core),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_v3_vector256_matched_chat_20261127.json")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()

    import torch
    from ziwago.app.data import TokenizedDialogPair
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    torch.set_num_threads(4)
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
        seed=args.seed, auto_load_checkpoint=False, runtime_version=20,
    )
    core = assistant.organism
    if assistant.loaded_checkpoint_info:
        raise RuntimeError("Matched NE probe must use one checkpoint-free organism.")
    item = _select_pair(core)
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))
    decoder = core.spiking_language_loop
    projector_before = decoder.w_projector.detach().clone()
    encoder_before = decoder.temporal_encoder.detach().clone()
    mesh_vector_encoder_before = decoder.mesh_vector_encoder.detach().clone()
    pair = TokenizedDialogPair(
        source_dataset="dolly15k_ne_mesh_matched_probe",
        stimulus_ids=list(item["prompt_ids"]),
        response_ids=list(item["response_ids"]),
        quality_reward_hint=1.0, split="train",
    )
    training = core.train_wave_with_neuromodulator_reward(
        [pair], wave_idx=1, training_modules=["hippocampus", "spiking"])
    projector_delta = decoder.w_projector.detach().float() - projector_before.float()
    encoder_delta = decoder.temporal_encoder.detach().float() - encoder_before.float()
    mesh_vector_encoder_delta = (
        decoder.mesh_vector_encoder.detach().float() - mesh_vector_encoder_before.float())
    training = dict(training)
    training.update({
        "pattern_projector_update_norm": float(
            projector_delta[:decoder.pattern_feature_dim].norm()),
        "rate_projector_update_norm": float(
            projector_delta[decoder.pattern_feature_dim:].norm()),
        "rate_to_pattern_projector_update_ratio": float(
            projector_delta[decoder.pattern_feature_dim:].norm()
            / projector_delta[:decoder.pattern_feature_dim].norm().clamp_min(1e-12)),
        "temporal_encoder_update_norm_observed": float(encoder_delta.norm()),
        "mesh_vector_encoder_update_norm_observed": float(mesh_vector_encoder_delta.norm()),
    })

    arms = {
        "on": _run_arm(assistant, item["prompt"], args.max_tokens, True),
        "off": _run_arm(assistant, item["prompt"], args.max_tokens, False),
    }
    on_tokens = [row.get("winner_token_id") for row in arms["on"]["token_trace"]]
    off_tokens = [row.get("winner_token_id") for row in arms["off"]["token_trace"]]
    aligned = min(len(on_tokens), len(off_tokens))
    changed_positions = [index for index in range(aligned)
                         if on_tokens[index] != off_tokens[index]]
    decoder_comparison = []
    all_mesh_norm_deltas = []
    all_decoder_deltas: dict[str, list[float]] = {}
    for on_row, off_row in zip(arms["on"]["token_trace"], arms["off"]["token_trace"]):
        event_norm_deltas = [
            float(on_event.get("mesh_output_norm") or 0.0)
            - float(off_event.get("mesh_output_norm") or 0.0)
            for on_event, off_event in zip(on_row["events"], off_row["events"])
        ]
        all_mesh_norm_deltas.extend(event_norm_deltas)
        on_stats, off_stats = on_row["decoder_stats"], off_row["decoder_stats"]
        deltas = {
            name: float(on_stats[name]) - float(off_stats[name])
            for name in ("range", "winner_contribution", "logit_l2_norm", "logit_rms",
                         "pattern_direction_norm", "temporal_rate_profile_norm",
                         "rate_component_logit_l2_norm", "rate_component_winner_value")
            if name in on_stats and name in off_stats
        }
        on_profile = on_stats.get("temporal_rate_profile")
        off_profile = off_stats.get("temporal_rate_profile")
        profile_delta = None
        if (isinstance(on_profile, list) and isinstance(off_profile, list)
                and len(on_profile) == len(off_profile)):
            profile_delta = [float(left) - float(right)
                             for left, right in zip(on_profile, off_profile)]
            deltas["temporal_rate_profile_l2_delta"] = sum(
                value * value for value in profile_delta) ** 0.5
        for name, value in deltas.items():
            all_decoder_deltas.setdefault(name, []).append(value)
        decoder_comparison.append({
            "position": on_row["position"],
            "token_id_on_off": [on_row["winner_token_id"], off_row["winner_token_id"]],
            "token_surface_on_off": [on_row["winner_surface"], off_row["winner_surface"]],
            "mean_mesh_norm_delta": sum(event_norm_deltas) / max(1, len(event_norm_deltas)),
            "max_abs_mesh_norm_delta": max([abs(value) for value in event_norm_deltas], default=0.0),
            "decoder_stat_deltas": deltas,
            "rate_argmax_without_rate_on_off": [
                on_stats.get("winner_without_rate"), off_stats.get("winner_without_rate")],
            "rate_changed_argmax_on_off": [
                on_stats.get("rate_changes_argmax"), off_stats.get("rate_changes_argmax")],
            "temporal_rate_profile_delta": profile_delta,
        })
    report = {
        "schema": "ziwago.mesh_v3_vector256_matched_chat.v1",
        "purpose": "matched normal chat through 256D tick-preserving MeshVectorFrame and one temporal decoder",
        "architecture_id": core.spiking_language_loop.architecture_id,
        "mesh_vector_dim": core.spiking_language_loop.mesh_vector_dim,
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "source": {
            "dataset": str(DATA_PATH.relative_to(ROOT)),
            "line_1based": item["line"],
            "sha256": item["sha256"],
            "prompt": item["prompt"],
            "local_training_target": item["response"],
            "target_given_to_generation": False,
        },
        "training": {
            key: training.get(key) for key in (
                "training_modules", "pairs", "tokens_trained", "spiking_token_updates",
                "spiking_neural_spike_tokens", "synaptic_mesh_update_norm_sum",
                "hippocampal_episodes_trained", "elapsed_sec",
                "pattern_projector_update_norm", "rate_projector_update_norm",
                "rate_to_pattern_projector_update_ratio",
                "temporal_encoder_update_norm_observed",
                "mesh_vector_encoder_update_norm_observed") if key in training
        },
        "matched_control": {
            "same_organism_and_weights": True,
            "state_and_rng_restored_between_arms": True,
            "only_arm_variable": "mesh_ne_surprise_gain_enabled",
            "aligned_token_count": aligned,
            "changed_token_positions": changed_positions,
            "first_divergence_position": changed_positions[0] if changed_positions else None,
            "on_token_ids": on_tokens,
            "off_token_ids": off_tokens,
            "mesh_output_norm_delta_abs_mean": (
                sum(abs(value) for value in all_mesh_norm_deltas)
                / max(1, len(all_mesh_norm_deltas))),
            "mesh_output_norm_delta_abs_max": max(
                [abs(value) for value in all_mesh_norm_deltas], default=0.0),
            "decoder_stat_delta_abs_mean": {
                name: sum(abs(value) for value in values) / max(1, len(values))
                for name, values in all_decoder_deltas.items()
            },
            "decoder_stat_delta_abs_max": {
                name: max([abs(value) for value in values], default=0.0)
                for name, values in all_decoder_deltas.items()
            },
            "decoder_by_position": decoder_comparison,
        },
        "arms": arms,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "training": report["training"],
        "matched_control": report["matched_control"],
        "arms": {key: {
            "enabled": value["enabled"], "chat": value["chat"],
            "token_trace_count": len(value["token_trace"]),
            "events_with_nonbaseline_gain": sum(
                1 for token in value["token_trace"] for event in token["events"]
                if any(abs(zone["ne_gain"] - 1.0) > 1e-8
                       for zone in event["zone_gains"])),
        } for key, value in arms.items()},
        "elapsed_seconds": report["elapsed_seconds"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

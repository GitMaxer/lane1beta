#!/usr/bin/env python3
"""Trace two fresh mesh-contextual-v2 inputs and one exact replay.

This is a wiring/liveness probe, not a quality evaluation or training run.
It constructs without a checkpoint, registers the full tokenizer vocabulary in
the untrained temporal decoder, and uses two distinct prompts plus an exact
replay. A small readout address bank exercises TDR context selection. Run on
Windows through:
  python tools/limited_run.py --ram-pct 55 --cpu-pct 40 \
      --log runs/mesh_contextual_v2_p2_trace_20261126.log -- \
      python tools/probes/mesh_contextual_v2_p2_trace.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


PROMPTS = (
    "The small vessel crossed the quiet harbor before sunrise.",
    "A violin rested beside the bright window during the storm.",
    "The small vessel crossed the quiet harbor before sunrise.",
)
READOUT_SEED_TEXT = " A signal crossed the mesh. The memory retained the scene."


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result == result and abs(result) != float("inf") else None


def _tensor_stats(value) -> dict[str, Any] | None:
    if value is None or not hasattr(value, "detach"):
        return None
    tensor = value.detach().float()
    count = int(tensor.numel())
    return {
        "shape": list(tensor.shape),
        "l2": float(tensor.norm()) if count else 0.0,
        "nonzero": int(tensor.count_nonzero()) if count else 0,
        "fraction_nonzero": float((tensor != 0).float().mean()) if count else 0.0,
    }


def _frame_report(core, frame) -> dict[str, Any]:
    spikes = frame.spikes_by_zone.detach().float()
    zone_rows = []
    for zone_id in range(int(spikes.shape[0])):
        zone_spikes = spikes[zone_id]
        zone_rows.append({
            "zone_id": int(zone_id),
            "zone_name": str(core.moe_cortex.columns[zone_id].name),
            "weight": float(frame.zone_weights[zone_id]),
            "spike_l2": float(zone_spikes.norm()),
            "spike_nonzero": int(zone_spikes.count_nonzero()),
            "spike_fraction": float((zone_spikes != 0).float().mean()),
        })
    chemistry = frame.chemistry
    chemistry_report = None
    if chemistry is not None:
        chemistry_report = {
            "tick_id": int(chemistry.tick_id),
            "phase": str(chemistry.phase),
            "global_state": {str(k): _number(v) for k, v in chemistry.global_state.items()},
            "zone_state_columns": ["ATP", "ADO", "load"],
            "zone_state": chemistry.zone_state.detach().float().tolist(),
        }
    telemetry = dict(frame.recurrent_telemetry or {})
    return {
        "tick_id": int(frame.tick_id),
        "active_zone_ids": [int(i) for i in frame.active_zone_ids],
        "zones": zone_rows,
        "chemistry": chemistry_report,
        "mesh_activity": _tensor_stats(frame.mesh_activity),
        "mesh_winner_zone_counts": {
            str(int(zone)): int((frame.mesh_winner_zones == zone).sum())
            for zone in frame.mesh_winner_zones.unique().tolist()
        } if frame.mesh_winner_zones is not None else {},
        "mesh_telemetry": dict(telemetry.get("synaptic_mesh", {})),
    }


def _run_prompt(assistant, prompt: str) -> dict[str, Any]:
    core = assistant.organism
    with core.evaluation_context(), __import__("torch").no_grad():
        prompt_ids = core.encode_text(prompt)
        q_raw = core.compute_stimulus_vec64(prompt_ids)
        q_vec, poles, first = core._prepare_language_query(
            prompt, q_raw, use_ngrams=False, fast=True)
        token_ids, logits, cortical_out, l5 = core._language_token_distribution(
            q_vec, [], 0, use_tdr=True, capture_channel_norms=True)
        frames = list(getattr(cortical_out, "zone_event_frames", ()))
        ranking = torch_topk_rows(logits, token_ids, core, k=5)
        mesh_activity = getattr(cortical_out, "mesh_activity", None)
        trace = list(getattr(core, "last_token_evidence_trace", []) or [])
        row = {
            "prompt": prompt,
            "prompt_token_count": len(prompt_ids),
            "query_l2": float(q_vec.detach().float().norm()),
            "query_pole_count": len(poles),
            "query_preparation_active_zones": list(
                getattr(first, "active_expert_names", ())),
            "decoder_vocabulary_size": len(token_ids),
            "decoder_vocabulary_status": "full tokenizer vocabulary; untrained bootstrap weights",
            "logit_stats": _tensor_stats(logits),
            "top5": ranking,
            "spike_count_window": float(cortical_out.spike_count_window.sum()),
            "combined_spikes": _tensor_stats(cortical_out.combined_spikes),
            "l5": _tensor_stats(l5),
            "temporal_population_bins": _tensor_stats(
                core.spiking_language_loop.last_mesh_vector_bins),
            "temporal_features": _tensor_stats(core.spiking_language_loop.last_features),
            "temporal_raw_spikes": _number(
                getattr(core.spiking_language_loop, "last_raw_spike_norm", 0.0)),
            "mesh_context": dict(getattr(core, "_last_mesh_context", {})),
            "tdr": dict(getattr(core, "_last_tdr_report", {}) or {}),
            "dwell": dict(getattr(cortical_out, "dwell_telemetry", {}) or {}),
            "frames": [_frame_report(core, frame) for frame in frames],
            "token_evidence": trace[-1] if trace else None,
        }
        final_mesh = (frames[-1].mesh_activity.detach().float().flatten().cpu().clone()
                      if frames and frames[-1].mesh_activity is not None else None)
        return row, final_mesh


def torch_topk_rows(logits, token_ids, core, k: int) -> list[dict[str, Any]]:
    if not logits.numel():
        return []
    import torch

    values, indices = torch.topk(logits.detach().float(), k=min(int(k), int(logits.numel())))
    return [{
        "rank": index + 1,
        "token_id": int(token_ids[int(col)]),
        "text": core.decode_token(int(token_ids[int(col)])),
        "score": float(values[index]),
    } for index, col in enumerate(indices.tolist())]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_contextual_v2_p2_trace_20261126.json")
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()

    import torch
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    torch.set_num_threads(4)
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
        seed=args.seed, auto_load_checkpoint=False, runtime_version=20,
    )
    core = assistant.organism
    if assistant.loaded_checkpoint_info:
        raise RuntimeError("P2 wiring trace must not restore a checkpoint.")

    readout_seed_ids = list(dict.fromkeys(
        core.encode_text(" ".join(PROMPTS) + READOUT_SEED_TEXT)))
    for token_id in readout_seed_ids:
        core.dendritic_plateau_readout._ensure_token_col(token_id)
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))
    core.tdr_candidate_budget = min(16, max(1, len(core.dendritic_plateau_readout.col_to_tok)))
    core.tdr_pool_a = min(8, core.tdr_candidate_budget)
    core.tdr_pool_b = min(8, core.tdr_candidate_budget)
    core.tdr_pool_c = min(4, core.tdr_pool_c)

    prompt_runs = [_run_prompt(assistant, prompt) for prompt in PROMPTS]
    rows = [row for row, _ in prompt_runs]
    mesh_patterns = [pattern for _, pattern in prompt_runs]
    comparison = {"available": False}
    if all(pattern is not None for pattern in mesh_patterns):
        cross_cosine = float(torch.nn.functional.cosine_similarity(
            mesh_patterns[0], mesh_patterns[1], dim=0, eps=1e-12))
        repeat_cosine = float(torch.nn.functional.cosine_similarity(
            mesh_patterns[0], mesh_patterns[2], dim=0, eps=1e-12))
        comparison = {
            "available": True,
            "cross_input_pattern_cosine": cross_cosine,
            "same_input_replay_cosine": repeat_cosine,
            "cross_input_pattern_l2_delta": float(
                (mesh_patterns[0] - mesh_patterns[1]).norm()),
            "repeat_pattern_l2_delta": float(
                (mesh_patterns[0] - mesh_patterns[2]).norm()),
            "interpretation": "compare input sensitivity with same-input repeatability; this is a diagnostic, not a quality score",
        }
    report = {
        "schema": "ziwago.mesh_contextual_v2_p2_trace.v1",
        "purpose": "fresh-organism wiring and signal-liveness trace; not quality evaluation",
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "decoder_vocab_size": len(core.spiking_language_loop.token_ids),
        "decoder_vocab_is_trained": False,
        "temporary_readout_address_vocab_size": len(core.dendritic_plateau_readout.col_to_tok),
        "tdr_context_budget": int(core.tdr_candidate_budget),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "prompt_pair_comparison": comparison,
        "rows": rows,
        "limitations": [
            "Fresh untrained weights cannot establish useful generation.",
            "Only one output token is decoded for each of two matched input probes.",
            "This run does not train, save, or migrate a checkpoint.",
            "The comparison stores scalar similarities, not full raster arrays.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "stage": "p2_trace_complete",
        "output": str(args.output.resolve()),
        "checkpoint_loaded": False,
        "decoder_vocab_size": report["decoder_vocab_size"],
        "elapsed_seconds": report["elapsed_seconds"],
        "prompts": [{
            "prompt": row["prompt"],
            "active_zones": row["query_preparation_active_zones"],
            "token_spikes": row["spike_count_window"],
            "mesh_norm": (row["frames"][-1]["mesh_activity"]["l2"]
                          if row["frames"] else None),
            "feature_norm": row["temporal_features"]["l2"],
            "tdr_selected": (row["tdr"].get("selected_candidates")
                             if row["tdr"] else None),
            "top_token": row["top5"][0] if row["top5"] else None,
        } for row in rows],
    }, ensure_ascii=False, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

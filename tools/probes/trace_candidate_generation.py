#!/usr/bin/env python3
"""Trace top mesh-decoder candidates for one v20 checkpoint generation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", default=None,
                        help="Prompt to test; defaults to a fully trained checkpoint record.")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--full-query-dwell", action="store_true",
                        help="Force full configured dwell on the prompt, matching training query setup.")
    parser.add_argument("--sleep-before-generation", action="store_true",
                        help="Run one explicit v20 sleep cycle on the loaded copy before chat.")
    parser.add_argument("--sleep-chunks", type=int, default=1,
                        help="Maximum bounded sleep_cycle calls before generation (loaded copy only).")
    parser.add_argument("--restore-zonal-weights-uniform", action="store_true",
                        help="Diagnostic only: reset zonal mesh weights in this loaded copy to their initial uniform values.")
    parser.add_argument("--teacher-forced-target-tokens", type=int, default=0,
                        help="Score this many leading target tokens from the selected trained pair before free-run.")
    args = parser.parse_args()

    import torch

    torch.set_num_threads(4)
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=args.checkpoint, workers=1,
        cpu_threads=4, seed=36036, runtime_version=20)
    core = assistant.organism
    loop = core.spiking_language_loop
    loaded_mesh_connection_health = _mesh_connection_health(core)
    diagnostic_interventions = []
    if args.restore_zonal_weights_uniform:
        mesh = core.moe_cortex.synaptic_mesh
        with torch.no_grad():
            mesh.zone_connection_weights.fill_(
                1.0 / float(mesh.connections_per_source))
        diagnostic_interventions.append(
            "reset_loaded_copy_zonal_mesh_weights_to_initial_uniform_distribution")
    post_intervention_mesh_connection_health = _mesh_connection_health(core)
    sleep_reports = []
    state_before_sleep = None
    state_after_sleep = None
    if args.sleep_before_generation:
        state_before_sleep = _cortical_state_summary(core)
        if args.sleep_chunks < 1:
            raise ValueError("--sleep-chunks must be at least one")
        for chunk in range(args.sleep_chunks):
            sleep_reports.append(assistant.genesis.sleep_cycle(
                wave_idx=chunk + 1, requested=(chunk == 0),
                max_ticks=core.life.cfg.max_sleep_ticks))
            if core.chemistry.is_awake:
                break
        state_after_sleep = _cortical_state_summary(core)
    if args.full_query_dwell:
        original_prepare_query = core._prepare_language_query

        def full_dwell_query(*call_args, **call_kwargs):
            call_kwargs["fast"] = False
            return original_prepare_query(*call_args, **call_kwargs)

        core._prepare_language_query = full_dwell_query
    expected = None
    source = None
    prompt = args.prompt
    if prompt is None:
        records = list(getattr(core, "language_memory_records", ()))
        trained = next((row for row in records
                        if row.get("training_status") == "fully_trained"
                        and isinstance(row.get("prompt"), str)
                        and isinstance(row.get("response"), str)), None)
        if trained is None:
            raise RuntimeError("Checkpoint contains no fully trained source pair.")
        prompt = trained["prompt"]
        expected = trained["response"]
        source = trained.get("source")
    teacher_forced_report = None
    teacher_forced_target_text = None
    if args.teacher_forced_target_tokens > 0 and expected is not None:
        target_ids = core.encode_text(expected)[:int(args.teacher_forced_target_tokens)]
        teacher_forced_target_text = core.decode_tokens(target_ids)
        teacher_forced_report = core.teacher_forced_likelihood(
            prompt, teacher_forced_target_text, top_k=5)
    rows: list[dict] = []
    original = core._language_token_distribution

    def traced(*call_args, **call_kwargs):
        token_ids, logits, cortical_out, l5 = original(*call_args, **call_kwargs)
        if logits.numel():
            count = min(5, int(logits.numel()))
            indices = torch.topk(logits.detach(), count).indices.tolist()
            frames = tuple(getattr(cortical_out, "zone_event_frames", ()))
            zonal_spike_count = sum(
                int(torch.count_nonzero(frame.spikes_by_zone).item())
                for frame in frames
                if isinstance(getattr(frame, "spikes_by_zone", None), torch.Tensor))
            mesh_winner_count = sum(
                int((frame.mesh_winner_zones >= 0).sum().item())
                for frame in frames
                if isinstance(getattr(frame, "mesh_winner_zones", None), torch.Tensor))
            mesh_frames = []
            for frame in frames:
                final_source = getattr(frame, "mesh_final_source", None)
                mesh_activity = getattr(frame, "mesh_activity", None)
                zone_weights = getattr(frame, "zone_weights", None)
                spikes_by_zone = getattr(frame, "spikes_by_zone", None)
                source_counts = {}
                if isinstance(final_source, torch.Tensor):
                    source_counts = {
                        "zonal": int((final_source >= 0).sum().item()),
                        "recurrent": int((final_source == -2).sum().item()),
                        "inactive": int((final_source == -1).sum().item()),
                    }
                zone_weight_summary = {}
                if isinstance(zone_weights, torch.Tensor) and zone_weights.numel():
                    weight_values = zone_weights.detach().float()
                    zone_weight_summary = {
                        "sum": float(weight_values.sum()),
                        "max": float(weight_values.max()),
                        "nonzero": int(torch.count_nonzero(weight_values).item()),
                    }
                zone_spikes = []
                if isinstance(spikes_by_zone, torch.Tensor):
                    zone_spikes = [
                        int(torch.count_nonzero(spikes_by_zone[index]).item())
                        for index in range(spikes_by_zone.shape[0])
                    ]
                mesh_frames.append({
                    "tick_id": int(getattr(frame, "tick_id", -1)),
                    "active_zone_ids": [int(value) for value in getattr(frame, "active_zone_ids", ())],
                    "source_counts": source_counts,
                    "zone_weight_summary": zone_weight_summary,
                    "zone_weight_nonzero": ([
                        {"zone": int(index), "weight": float(zone_weights[index])}
                        for index in torch.nonzero(zone_weights, as_tuple=False).reshape(-1).tolist()
                    ] if isinstance(zone_weights, torch.Tensor) else []),
                    "zone_spike_counts": zone_spikes,
                    "activity_norm": (float(mesh_activity.detach().float().norm())
                                      if isinstance(mesh_activity, torch.Tensor) else None),
                    "activity_nonzero": (int(torch.count_nonzero(mesh_activity).item())
                                         if isinstance(mesh_activity, torch.Tensor) else None),
                    "synaptic_mesh": dict((getattr(frame, "recurrent_telemetry", {}) or {})
                                          .get("synaptic_mesh", {})),
                    "zone_channels": [
                        row for row in (getattr(frame, "recurrent_telemetry", {}) or {}).get("zone_channels", [])
                        if row.get("active") or row.get("spike_norm", 0.0) > 0.0
                    ],
                })
            rows.append({
                "position": int(call_args[2] if len(call_args) > 2 else call_kwargs.get("pos", -1)),
                "prefix": [int(t) for t in (call_args[1] if len(call_args) > 1 else call_kwargs.get("prefix", ()))],
                "top5": [{"id": int(token_ids[i]), "surface": core.decode_token(int(token_ids[i])),
                          "logit": float(logits[i].detach().float())}
                         for i in indices],
                "spikes": float(cortical_out.spike_count_window.sum()),
                "zonal_spike_count": zonal_spike_count,
                "mesh_winner_count": mesh_winner_count,
                "mesh_frames": mesh_frames,
                "l5_norm": float(l5.detach().float().norm()),
                "combined_spike_nonzero": int(torch.count_nonzero(cortical_out.combined_spikes)),
                "combined_l5_norm": float(cortical_out.combined_l5_drive.detach().float().norm()),
                "active_experts": list(cortical_out.active_expert_names),
                "active_column_phase1": [
                    {"column_id": int(column_id), **dict(core.moe_cortex.columns[int(column_id)].last_phase1_stats)}
                    for column_id in cortical_out.active_expert_ids
                ],
                "dwell": dict(getattr(cortical_out, "dwell_telemetry", {}) or {}),
                "feature_norm": float(loop.last_feature_norm),
                "raw_spike_feature_norm": float(loop.last_raw_spike_norm),
                "feature_components": loop.feature_component_telemetry(),
                "vocab_size": len(token_ids),
            })
        return token_ids, logits, cortical_out, l5

    core._language_token_distribution = traced
    asleep_after_sleep_budget = bool(args.sleep_before_generation and not core.chemistry.is_awake)
    result = (None if asleep_after_sleep_budget else
              assistant.chat(prompt, max_tokens=args.max_tokens))
    output = {
        "checkpoint": str(args.checkpoint.resolve()),
        "prompt": prompt,
        "query_mode": "full_configured_dwell" if args.full_query_dwell else "production_fast_one_tick",
        "source": source,
        "expected_response": expected,
        "teacher_forced_target_text": teacher_forced_target_text,
        "teacher_forced_report": teacher_forced_report,
        "learned_vocab_size": len(loop.token_ids),
        "mesh_updates": int(loop.total_updates),
        "loaded_mesh_connection_health": loaded_mesh_connection_health,
        "post_intervention_mesh_connection_health": post_intervention_mesh_connection_health,
        "diagnostic_interventions": diagnostic_interventions,
        "sleep_reports": sleep_reports,
        "generation_skipped_while_asleep": asleep_after_sleep_budget,
        "cortical_state_before_sleep": state_before_sleep,
        "cortical_state_after_sleep": state_after_sleep,
        "generated": result.get("pure_weight_generated_response", "") if result else "",
        "exact_match": (" ".join(str(result.get("pure_weight_generated_response", "")).split())
                        == " ".join(expected.split()) if expected is not None and result else None),
        "generated_tokens_count": result.get("generated_tokens_count") if result else 0,
        "generation_finish_reason": result.get("generation_finish_reason") if result else "skipped_while_asleep",
        "stopped_by_learned_eos": result.get("stopped_by_learned_eos") if result else None,
        "selected_beam_idx": result.get("selected_beam_idx") if result else None,
        "calls": rows[:80],
        "token_evidence_trace": [
            {k: row.get(k) for k in ("position", "prefix", "winner", "candidate_count", "spike_count", "l5_norm", "context")}
            for row in (result or {}).get("token_evidence_trace", [])[:24]
        ],
    }
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)
    return 0


def _mesh_connection_health(core) -> dict:
    """Report current structural support without changing the loaded model."""
    import torch

    mesh = getattr(getattr(core, "moe_cortex", None), "synaptic_mesh", None)
    if mesh is None:
        return {"available": False}

    def summary(weights: torch.Tensor) -> dict:
        values = weights.detach().float()
        support = values > 0.0
        row_support = support.sum(dim=-1)
        active_rows = row_support > 0
        positive_values = values[support]
        return {
            "shape": list(values.shape),
            "active_edges": int(support.sum().item()),
            "total_edges": int(support.numel()),
            "active_fraction": float(support.float().mean().item()),
            "active_source_rows": int(active_rows.sum().item()),
            "total_source_rows": int(active_rows.numel()),
            "zero_source_rows": int((~active_rows).sum().item()),
            "mean_edges_per_active_row": (
                float(row_support[active_rows].float().mean().item())
                if bool(active_rows.any().item()) else 0.0),
            "positive_weight_min": (
                float(positive_values.min().item()) if positive_values.numel() else 0.0),
            "positive_weight_max": (
                float(positive_values.max().item()) if positive_values.numel() else 0.0),
        }

    zonal = mesh.zone_connection_weights.detach().float()
    zonal_support = zonal > 0.0
    by_zone = []
    for zone_id in range(int(zonal.shape[0])):
        zone_support = zonal_support[zone_id]
        active_rows = zone_support.any(dim=-1)
        by_zone.append({
            "zone": zone_id,
            "active_edges": int(zone_support.sum().item()),
            "total_edges": int(zone_support.numel()),
            "active_source_rows": int(active_rows.sum().item()),
            "total_source_rows": int(active_rows.numel()),
            "zero_source_rows": int((~active_rows).sum().item()),
        })
    return {
        "available": True,
        "zonal": summary(zonal),
        "zonal_by_zone": by_zone,
        "recurrent": summary(mesh.recurrent_connection_weights),
    }


def _cortical_state_summary(core) -> dict:
    columns = core.moe_cortex.columns
    energies, adenosine, thresholds, down_phase = [], [], [], []
    for column in columns:
        pyr = column.pyr
        energies.append(float(pyr.energy.detach().float().mean()))
        adenosine.append(float(pyr.ado_i.detach().float().mean()))
        thresholds.append(float(pyr.theta.detach().float().mean()))
        mask = getattr(pyr, "down_phase_mask", None)
        down_phase.append(float(mask.detach().float().mean()) if mask is not None else 0.0)
    return {
        "physiology": core.chemistry.telemetry(),
        "column_energy_mean": sum(energies) / max(1, len(energies)),
        "column_ado_mean": sum(adenosine) / max(1, len(adenosine)),
        "column_threshold_mean": sum(thresholds) / max(1, len(thresholds)),
        "column_down_phase_fraction_mean": sum(down_phase) / max(1, len(down_phase)),
    }


if __name__ == "__main__":
    raise SystemExit(main())

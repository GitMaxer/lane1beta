"""Trace one first-token event from cortical drive through mesh decoder.

Uses the deterministic tiny fixture with matched output vocabulary. This is a
mechanism diagnostic, not a useful-generation benchmark.
Run with tools/limited_run.py.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from test_v19_spiking_language import tiny_core  # noqa: E402
from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair  # noqa: E402


PAIR = TokenizedDialogPair("source", [1, 3], [1, 2, 3, 4, 5, 6, 7], 2.5)
PROMPT = "What sensory signals?"


def summarize_mesh_output(out) -> dict[str, object]:
    frames = []
    for frame in tuple(out.zone_event_frames):
        proposal = getattr(frame, "mesh_winner_zones", None)
        final = getattr(frame, "mesh_final_source", None)
        spikes = getattr(frame, "spikes_by_zone", None)
        activity = getattr(frame, "mesh_activity", None)
        source_counts = {}
        if isinstance(final, torch.Tensor):
            source_counts = {
                "zonal": int((final >= 0).sum()),
                "recurrent": int((final == -2).sum()),
                "inactive": int((final == -1).sum()),
            }
        tel = dict(getattr(frame, "recurrent_telemetry", {}) or {})
        frames.append({
            "tick_id": int(frame.tick_id),
            "active_zone_ids": list(frame.active_zone_ids),
            "zone_spike_count": int(torch.count_nonzero(spikes))
            if isinstance(spikes, torch.Tensor) else None,
            "zonal_proposal_count": int((proposal >= 0).sum())
            if isinstance(proposal, torch.Tensor) else None,
            "final_source_counts": source_counts,
            "mesh_activity_norm": float(activity.float().norm())
            if isinstance(activity, torch.Tensor) else None,
            "mesh_telemetry": dict(tel.get("synaptic_mesh", {})),
        })
    return {
        "frame_count": len(frames),
        "frames": frames,
        "combined_spikes_norm": float(out.combined_spikes.float().norm()),
        "spike_count_window": float(out.spike_count_window.float().sum()),
    }


def trace_case(trained: bool, reset_component: str = "none",
               restore_checkpoint: bool = True,
               homeostasis_tau_ms: float | None = None) -> dict[str, object]:
    torch.manual_seed(20261206)
    core = tiny_core()
    if trained:
        core.train_wave_with_neuromodulator_reward([PAIR])
        with tempfile.TemporaryDirectory(prefix="ziwago_spike_trace_") as tmp:
            checkpoint = Path(tmp) / "tiny.pt"
            core.save_self_contained_checkpoint(checkpoint)
            if restore_checkpoint:
                restored = tiny_core()
                restored.load_self_contained_checkpoint(checkpoint)
                core = restored
            if reset_component == "columns":
                cortex = core.moe_cortex
                for column in cortex.columns:
                    column.reset_state(1, device=column.pyr.v_s.device,
                                       dtype=column.pyr.v_s.dtype)
            elif reset_component == "neurons":
                for column in core.moe_cortex.columns:
                    column.pyr.reset_state(1, device=column.pyr.v_s.device,
                                           dtype=column.pyr.v_s.dtype)
            elif reset_component == "soma":
                for column in core.moe_cortex.columns:
                    pool = column.pyr
                    pool.v_s.fill_(pool.cfg.e_l)
                    pool.refr.zero_()
            elif reset_component == "membrane":
                for column in core.moe_cortex.columns:
                    pool = column.pyr
                    pool.v_s.fill_(pool.cfg.e_l)
                    pool.v_d.fill_(pool.cfg.e_l)
                    pool.v_a.fill_(pool.cfg.e_l)
                    pool.refr.zero_()
            elif reset_component == "threshold":
                for column in core.moe_cortex.columns:
                    pool = column.pyr
                    pool.theta.fill_(pool.cfg.theta)
                    pool.theta_base.fill_(pool.cfg.theta)
            elif reset_component == "alif":
                for column in core.moe_cortex.columns:
                    pool = column.pyr
                    pool.theta.copy_(pool.theta_base)
            elif reset_component == "mesh":
                core.moe_cortex.synaptic_mesh.population_state.zero_()
            elif reset_component != "none":
                raise ValueError(f"unknown reset component: {reset_component}")
            if reset_component == "columns":
                cortex.synaptic_mesh.population_state.zero_()
        if homeostasis_tau_ms is not None:
            for column in core.moe_cortex.columns:
                column.pyr.cfg.theta_homeostasis_tau_ms = float(homeostasis_tau_ms)
    else:
        # Match the trained fixture's decoder vocabulary while leaving its
        # readout weights and local associations untrained.
        for token_id in range(1, 8):
            core.dendritic_plateau_readout._ensure_token_col(token_id)
        core.spiking_language_loop.ensure_tokens(list(range(1, 8)))

    cortical_steps: list[dict[str, object]] = []
    token_outputs: list[dict[str, object]] = []
    phase = {"name": "prompt_preparation"}
    last_call = {}

    for zone_id, column in enumerate(core.moe_cortex.columns):
        original_step = column.pyr.step

        def capture_neuron_step(*args, _orig=original_step, _zone=zone_id,
                                _column=column, **kwargs):
            g_ampa = args[0] if args else kwargs.get("g_ampa")
            g_nmda = args[1] if len(args) > 1 else kwargs.get("g_nmda")
            g_gaba = args[2] if len(args) > 2 else kwargs.get("g_gaba")
            i_ext = kwargs.get("i_ext")
            if i_ext is None and len(args) > 3:
                i_ext = args[3]
            pool = _column.pyr
            histamine = float(kwargs.get("histamine", 0.0))
            ahp_block = kwargs.get("ahp_block")
            h1_block = (histamine / (histamine + 0.4)
                        if ahp_block is None else float(ahp_block))
            ca_before = float(pool.ca.detach().float().mean())
            energy_before = float(pool.energy.detach().float().mean())
            ado_before = float(pool.ado_i.detach().float().mean())
            estimated_g_ahp = 0.08 * ca_before * (1.0 - h1_block) * max(
                1.0, float(kwargs.get("rate_ceiling", 1.0)))
            estimated_g_met = float(pool.met_gain) * (
                pool.cfg.k_atp * (1.0 - energy_before) ** 2
                + pool.cfg.k_girk * ado_before)
            result = _orig(*args, **kwargs)
            if phase["name"] == "first_token_decoder":
                v_pre = result.v_s_pre_reset.detach().float()
                theta = result.theta_eff.detach().float()
                spikes = result.s.detach().float()
                cortical_steps.append({
                    "zone_id": _zone,
                    "zone_name": str(_column.name),
                    "g_ampa_norm": float(g_ampa.detach().float().norm())
                    if isinstance(g_ampa, torch.Tensor) else None,
                    "g_ampa_mean": float(g_ampa.detach().float().mean())
                    if isinstance(g_ampa, torch.Tensor) else None,
                    "g_ampa_max": float(g_ampa.detach().float().max())
                    if isinstance(g_ampa, torch.Tensor) else None,
                    "g_nmda_norm": float(g_nmda.detach().float().norm())
                    if isinstance(g_nmda, torch.Tensor) else None,
                    "g_gaba_norm": float(g_gaba.detach().float().norm())
                    if isinstance(g_gaba, torch.Tensor) else None,
                    "i_ext_norm": float(i_ext.detach().float().norm())
                    if isinstance(i_ext, torch.Tensor) else None,
                    "i_ext_mean": float(i_ext.detach().float().mean())
                    if isinstance(i_ext, torch.Tensor) else None,
                    "v_s_pre_reset_min": float(v_pre.min()),
                    "v_s_pre_reset_max": float(v_pre.max()),
                    "theta_eff_min": float(theta.min()),
                    "theta_eff_max": float(theta.max()),
                    "max_voltage_over_threshold": float((v_pre - theta).max()),
                    "spikes": int(torch.count_nonzero(spikes)),
                    "theta_after_mean": float(pool.theta.detach().float().mean()),
                    "theta_base_after_mean": float(
                        pool.theta_base.detach().float().mean()),
                    "alif_offset_after_mean": float(
                        (pool.theta - pool.theta_base).detach().float().mean()),
                    "ip_gain_after_mean": float(pool.ip_gain.detach().float().mean()),
                    "v_d_after_mean": float(pool.v_d.detach().float().mean()),
                    "v_a_after_mean": float(pool.v_a.detach().float().mean()),
                    "energy_before_mean": energy_before,
                    "energy_after_mean": float(pool.energy.detach().float().mean()),
                    "ado_before_mean": ado_before,
                    "ado_after_mean": float(pool.ado_i.detach().float().mean()),
                    "ca_before_mean": ca_before,
                    "ca_after_mean": float(pool.ca.detach().float().mean()),
                    "estimated_g_ahp": estimated_g_ahp,
                    "estimated_g_met": estimated_g_met,
                    "histamine": histamine,
                    "h1_block": h1_block,
                })
            return result

        column.pyr.step = capture_neuron_step

    original_loop_step = core.spiking_language_loop.step

    def capture_loop_step(*args, **kwargs):
        phase["name"] = "first_token_decoder"
        last_call["args"] = args
        last_call["kwargs"] = dict(kwargs)
        try:
            scores, out = original_loop_step(*args, **kwargs)
        finally:
            phase["name"] = "prompt_preparation"
        loop = core.spiking_language_loop
        candidate_ids = list(args[1]) if len(args) > 1 else []
        candidate_index = int(scores.argmax()) if scores.numel() else None
        alif_offsets = [
            float((column.pyr.theta - column.pyr.theta_base).detach().float().mean())
            for column in core.moe_cortex.columns
        ]
        token_outputs.append({
            "candidate_ids": candidate_ids,
            "candidate_argmax_id": (candidate_ids[candidate_index]
                                    if candidate_index is not None else None),
            "vocabulary_width": int(scores.numel()),
            "score_min": float(scores.min()) if scores.numel() else None,
            "score_max": float(scores.max()) if scores.numel() else None,
            "score_argmax": int(scores.argmax()) if scores.numel() else None,
            "mesh_output": summarize_mesh_output(out),
            "last_raw_spike_norm": float(loop.last_raw_spike_norm),
            "last_zonal_spike_count": int(loop.last_zonal_spike_count),
            "last_mesh_winner_count": int(loop.last_mesh_winner_count),
            "last_spike_nonzero": bool(loop.last_spike_nonzero),
            "last_features_norm": float(loop.last_feature_norm),
            "last_pattern_direction_norm": float(
                loop.last_features[:loop.pattern_feature_dim].float().norm()),
            "last_rate_profile_norm": float(
                loop.last_features[loop.pattern_feature_dim:].float().norm()),
            "alif_offset_mean_by_zone_mV": alif_offsets,
        })
        return scores, out

    core.spiking_language_loop.step = capture_loop_step
    initial_neuron_state = [
        {
            "zone_id": zone_id,
            "v_s_mean": float(column.pyr.v_s.float().mean()),
            "v_d_mean": float(column.pyr.v_d.float().mean()),
            "v_a_mean": float(column.pyr.v_a.float().mean()),
            "theta_mean": float(column.pyr.theta.float().mean()),
            "theta_base_mean": float(column.pyr.theta_base.float().mean()),
                "alif_adaptation_mean": float(
                    (column.pyr.theta - column.pyr.theta_base).float().mean()),
            "refr_mean": float(column.pyr.refr.float().mean()),
            "energy_mean": float(column.pyr.energy.float().mean()),
            "ado_mean": float(column.pyr.ado_i.float().mean()),
        }
        for zone_id, column in enumerate(core.moe_cortex.columns)
    ]
    before_clock = int(core.chemistry.tick)
    result = core.pure_neural_generate_response(PROMPT, max_tokens=8)
    recovery_attempts = []
    if token_outputs and not token_outputs[-1]["last_spike_nonzero"] and last_call:
        args = last_call["args"]
        kwargs = last_call["kwargs"]
        for retry in range(1, 17):
            phase["name"] = "first_token_decoder"
            scores, out = original_loop_step(*args, **kwargs)
            current = token_outputs[-1]
            recovery_attempts.append({
                "retry": retry,
                "event": bool(core.spiking_language_loop.last_spike_nonzero),
                "raw_spike_norm": float(core.spiking_language_loop.last_raw_spike_norm),
                "feature_norm": float(core.spiking_language_loop.last_feature_norm),
                "mesh_winner_count": int(core.spiking_language_loop.last_mesh_winner_count),
                "score_span": float(scores.max() - scores.min()) if scores.numel() else 0.0,
            })
            if core.spiking_language_loop.last_spike_nonzero:
                break
        phase["name"] = "prompt_preparation"
    return {
        "case": (
            f"trained_tau_{homeostasis_tau_ms:g}ms" if homeostasis_tau_ms is not None else
            f"trained_reset_{reset_component}" if reset_component != "none" else
            "trained_minimal_checkpoint" if restore_checkpoint and trained else
            "trained_live_state" if trained else "untrained_matched_vocab"),
        "training_updates_before_decode": int(core.spiking_language_loop.total_updates),
        "clock_delta": int(core.chemistry.tick) - before_clock,
        "response": result["pure_weight_generated_response"],
        "finish_reason": result["generation_finish_reason"],
        "initial_neuron_state": initial_neuron_state,
        "token_outputs": token_outputs,
        "eventless_same_prefix_retries": recovery_attempts,
        "neuron_steps_during_first_token": cortical_steps,
    }


def main() -> None:
    torch.set_num_threads(1)
    print(json.dumps({
        "prompt": PROMPT,
        "purpose": "trace event gating only; not a quality evaluation",
        "cases": [
            trace_case(False),
            trace_case(True, homeostasis_tau_ms=1.0),
            trace_case(True, homeostasis_tau_ms=300.0),
        ],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

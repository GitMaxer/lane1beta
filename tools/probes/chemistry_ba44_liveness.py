#!/usr/bin/env python3
"""Paired, non-mutating diagnostic for chemistry actuation and BA44 drive.

Uses a fresh organism by default so a noisy legacy checkpoint cannot influence
the result. It measures same-input chemistry on/off token decisions, BA44's
actual spike/L5 output over an input-scale sweep, and serialized state/tick cost
for legacy NeuroChemistry versus v20 OrganismPhysiology.
"""
from __future__ import annotations

import json
import argparse
import hashlib
import pickle
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import torch
import torch.nn.functional as F

from ziwago.config import ChemistryCfg
from ziwago.chemistry.modulators import NeuroChemistry
from ziwago.organism.physiology import OrganismPhysiology
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14


def _state_bytes(owner) -> int:
    """Serialized owner state size, including tensors and configuration."""
    return len(pickle.dumps(vars(owner), protocol=5))


def _timed_ticks(owner, kind: str, steps: int = 400) -> dict:
    load = torch.full((owner.n_zones,), 0.12, dtype=torch.float64) if kind == "v20" else None
    tracemalloc.start()
    t0 = time.perf_counter()
    for i in range(steps):
        signal = (i % 11) / 10.0
        if kind == "v20":
            owner.advance(load, ca_mean=0.12, novelty=signal, attention=0.65,
                          stress=0.08, drive=0.55, dt_ms=1.0)
        else:
            owner.update(activity=0.45, rpe=0.05, novelty=signal,
                         attention=0.65, drive=0.55, stress=0.08,
                         spikes=0.12, dt_ms=1.0)
            owner.ecb_update(ca_mean=0.12, dt_ms=1.0)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "steps": steps,
        "elapsed_ms": round(elapsed * 1000.0, 3),
        "mean_us_per_step": round(elapsed * 1e6 / steps, 3),
        "python_heap_peak_bytes": int(peak),
    }


def _timed_policy_gains(core, steps: int = 400) -> dict:
    features = core._chemistry_policy_features(core.w_stimulus_to_onset.device)
    tracemalloc.start()
    started = time.perf_counter()
    for _ in range(steps):
        core._chemistry_path_policy_gains(features)
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "steps": steps,
        "elapsed_ms": round(elapsed * 1000.0, 3),
        "mean_us_per_step": round(elapsed * 1e6 / steps, 3),
        "python_heap_peak_bytes": int(peak),
        "weight_bytes": int(core.chemistry_path_policy_weights.numel()
                             * core.chemistry_path_policy_weights.element_size()),
    }


def _column_stats(core, expert_ids) -> dict:
    result = {}
    for cid in list(expert_ids)[:4]:
        col = core.moe_cortex.columns[int(cid)]
        stats = dict(getattr(col, "last_phase1_stats", {}) or {})
        item = {key: float(value) for key, value in stats.items()
                if isinstance(value, (int, float))}
        for name, tensor in (("v_s", col.pyr.v_s), ("theta", col.pyr.theta),
                             ("v_d", col.pyr.v_d), ("v_a", col.pyr.v_a),
                             ("energy", col.pyr.energy), ("ado_i", col.pyr.ado_i),
                             ("refractory", col.pyr.refr),
                             ("last_i_ff", col.pyr.last_i_ff),
                             ("last_i_fb", col.pyr.last_i_fb),
                             ("last_i_inh", col.pyr.last_i_inh),
                             ("last_x_ff", getattr(col, "_last_x_ff", None))):
            if tensor is None or not isinstance(tensor, torch.Tensor) or not tensor.numel():
                continue
            data = tensor.detach().float()
            item[name] = {
                "mean": float(data.mean()),
                "min": float(data.min()),
                "max": float(data.max()),
                "norm": float(data.norm()),
            }
        item["met_gain"] = float(getattr(col.pyr, "met_gain", 1.0))
        cfg = col.pyr.cfg
        if isinstance(col.pyr.energy, torch.Tensor) and isinstance(col.pyr.ado_i, torch.Tensor):
            g_met = float(getattr(col.pyr, "met_gain", 1.0)) * (
                cfg.k_atp * (1.0 - col.pyr.energy.detach().float()).square()
                + cfg.k_girk * col.pyr.ado_i.detach().float())
            item["g_met"] = {
                "mean": float(g_met.mean()), "max": float(g_met.max()),
                "norm": float(g_met.norm()),
            }
        result[str(cid)] = item
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Optional current v20 candidate; omitted means a fresh organism.")
    parser.add_argument("--sequential-train-tokens", type=int, default=16,
                        help="Gold-prefix tokens to profile with persistent cortical state.")
    parser.add_argument("--sleep-before-probe", action="store_true",
                        help="Run one requested v20 sleep cycle before measuring checkpoint-state BA44.")
    args = parser.parse_args()
    torch.set_num_threads(4)

    # Chemistry-only owner comparison. The legacy object has no zonal pools;
    # current state includes the actual v20 zonal arrays and sleep controller.
    legacy = NeuroChemistry(ChemistryCfg())
    current = OrganismPhysiology(n_zones=16)
    chemistry_cost = {
        "legacy_neurochemistry": {
            "serialized_state_bytes": _state_bytes(legacy),
            "tick": _timed_ticks(legacy, "legacy"),
        },
        "v20_organism_physiology": {
            "serialized_state_bytes": _state_bytes(current),
            "tick": _timed_ticks(current, "v20"),
            "zones": current.n_zones,
        },
    }

    checkpoint_sha256 = None
    assistant = None
    if args.checkpoint is None:
        core = ZiwagoPureSynapticDialogueOrganismV14(
            root=ROOT, workers=1, cpu_threads=4, seed=20261120)
    else:
        digest = hashlib.sha256()
        with Path(args.checkpoint).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        checkpoint_sha256 = digest.hexdigest()
        from ziwago_assistant import ZiwagoBiologicalSNNAssistant
        assistant = ZiwagoBiologicalSNNAssistant(
            root=ROOT, checkpoint_path=Path(args.checkpoint), workers=1,
            cpu_threads=4, seed=20261120, expected_checkpoint_sha256=checkpoint_sha256,
            runtime_version=20)
        core = assistant.organism
    core.neuromodulation_enabled = True
    core.chemistry_actuation_enabled = True
    core.tdr_enabled = False  # Hold candidate list fixed across A/B.
    core.ba44_syntax_enabled = False  # Isolate chemistry from syntax proposal.
    pre_probe_sleep = None
    if args.sleep_before_probe:
        if assistant is None:
            parser.error("--sleep-before-probe requires --checkpoint")
        pre_probe_sleep = assistant.genesis.sleep_cycle(wave_idx=0, requested=True)

    prompt = "What do the company's stated goals include?"
    prefix_text = "The company who's stated goals"
    prefix = core.encode_text(prefix_text)
    q_vec = core.compute_stimulus_vec64(core.encode_text(prompt))
    candidate_ids = list(dict.fromkeys(
        prefix + core.encode_text(" he include slept then who") + [core.eos_token_id]))
    for token_id in candidate_ids:
        core.dendritic_plateau_readout._ensure_token_col(token_id)

    # Anchor the relative gain reference at the constructor state, then move
    # the living chemistry to a deterministic non-reference state.
    baseline_gains = core.neuromodulatory_gains()
    reference_chemistry_axes = {
        key: float(getattr(core.chemistry.s, key))
        for key in ("da", "da_phasic", "ne", "ach", "ht", "cort", "ecb", "ado")
    }
    reference_dynamic_state = core.export_language_dynamic_state(
        include_synapse_matrices=False)
    zone_load = torch.full((core.chemistry.n_zones,), 0.18, dtype=torch.float64)
    for _ in range(16):
        core.chemistry.advance(zone_load, ca_mean=0.25, novelty=0.9,
                              attention=0.85, stress=0.15, drive=0.75, dt_ms=10.0)
    driven_state = {
        "axes": {key: float(getattr(core.chemistry.s, key))
                 for key in ("da", "da_phasic", "ne", "ach", "ht", "cort", "ecb")},
        "gains": core.neuromodulatory_gains(),
    }
    chemistry_cost["chemistry_path_policy"] = _timed_policy_gains(core)
    dynamic_state = core.export_language_dynamic_state(include_synapse_matrices=False)

    chemistry_runs = {}
    for name, enabled in (("on", True), ("off", False)):
        core.load_language_dynamic_state(dynamic_state)
        core.chemistry_actuation_enabled = enabled
        token_ids, logits, token_moe, _ = core._language_token_distribution(
            q_vec, prefix, len(prefix), use_tdr=False)
        top = torch.topk(logits.detach().float(), min(5, logits.numel()))
        chemistry_runs[name] = {
            "enabled": enabled,
            "candidate_ids": [int(token) for token in token_ids],
            "argmax_token_id": int(token_ids[int(logits.argmax().item())]),
            "argmax_text": core.decode_token(int(token_ids[int(logits.argmax().item())])),
            "top5": [{"token_id": int(token_ids[int(i)]),
                      "text": core.decode_token(int(token_ids[int(i)])),
                      "logit": float(score)}
                     for score, i in zip(top.values.tolist(), top.indices.tolist())],
            "actuation": dict(core.last_chemistry_actuation),
            "spikes_sum": float(token_moe.combined_spikes.detach().float().sum()),
            "l5_norm": float(token_moe.combined_l5_drive.detach().float().norm()),
        }
    shared = sorted(set(chemistry_runs["on"]["candidate_ids"])
                    & set(chemistry_runs["off"]["candidate_ids"]))

    path_policy_runs = {}
    for name, enabled in (("learned_policy_on", True), ("learned_policy_off", False)):
        core.load_language_dynamic_state(dynamic_state)
        core.chemistry_actuation_enabled = True
        core.chemistry_path_policy_enabled = enabled
        token_ids, logits, _, _ = core._language_token_distribution(
            q_vec, prefix, len(prefix), use_tdr=False)
        path_policy_runs[name] = {
            "enabled": enabled,
            "argmax_token_id": int(token_ids[int(logits.argmax().item())]),
            "argmax_text": core.decode_token(int(token_ids[int(logits.argmax().item())])),
            "top5": [int(token_ids[int(i)]) for i in torch.topk(
                logits.detach().float(), min(5, logits.numel())).indices.tolist()],
            "actuation": dict(core.last_chemistry_actuation),
        }

    # Directly apply the exact vector entering SpikingLanguageLoop's cortical
    # step at a range of amplitudes. Restore the same neural state per point.
    core.load_language_dynamic_state(dynamic_state)
    last_surface = core.get_vec64(prefix[-1]) if prefix else torch.zeros_like(q_vec)
    token_input = core._transmit_temporal_vector(F.normalize(q_vec + last_surface, p=2, dim=0))
    concepts = core._language_concept_labels(prefix)
    scale_rows = []
    for scale in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0,
                  16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0):
        core.load_language_dynamic_state(dynamic_state)
        out = core._inference_cortical_step(token_input * scale, concepts=concepts)
        spikes = out.combined_spikes.detach().float()
        l5 = out.combined_l5_drive.detach().float()
        features = core.spiking_language_loop.cortical_features(out)
        scale_rows.append({
            "input_scale": scale,
            "input_norm": float((token_input * scale).norm()),
            "active_experts": list(out.active_expert_ids),
            "spikes_nonzero": int(torch.count_nonzero(spikes)),
            "spikes_sum": float(spikes.sum()),
            "spikes_max": float(spikes.max()) if spikes.numel() else 0.0,
            "l5_norm": float(l5.norm()),
            "l5_max_abs": float(l5.abs().max()) if l5.numel() else 0.0,
            "spiking_feature_norm": float(features.norm()),
            "columns": _column_stats(core, out.active_expert_ids),
        })

    # Compare the held-out stress prompt with real training contexts. Training
    # telemetry showed sparse spikes, so this distinguishes an entirely silent
    # SNN from a context-dependent threshold crossing.
    training_path = ROOT / "data" / "hf" / "squad" / "language_v19_v12_repeat" / "train.jsonl"
    unique_training_rows = {}
    if training_path.is_file():
        for line in training_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            unique_training_rows.setdefault(str(row.get("prompt", "")), row)
    training_prefix_rows = []
    for row in list(unique_training_rows.values())[:6]:
        query_ids = core.encode_text(str(row.get("prompt", "")))
        response_ids = core.encode_text(str(row.get("response", "")))
        if not query_ids or len(response_ids) < 2:
            continue
        query_vec = core.compute_stimulus_vec64(query_ids)
        positions = sorted(set((0, len(response_ids) // 2, len(response_ids) - 1)))
        for position in positions:
            core.load_language_dynamic_state(dynamic_state)
            prefix_ids = response_ids[:position]
            _, out, l5, _ = core._language_token_components(
                query_vec, prefix_ids, position, full_cortical_context=True,
                cortical_learning=False)
            spikes = out.combined_spikes.detach().float()
            features = core.spiking_language_loop.last_features.detach().float()
            training_prefix_rows.append({
                "prompt": str(row.get("prompt", "")),
                "position": position,
                "prefix_text": core.decode_tokens(prefix_ids),
                "target_surface": core.decode_token(response_ids[position]),
                "active_experts": list(out.active_expert_ids),
                "spikes_nonzero": int(torch.count_nonzero(spikes)),
                "spikes_sum": float(spikes.sum()),
                "l5_norm": float(l5.detach().float().norm()),
                "spiking_feature_norm": float(features.norm()),
                "columns": _column_stats(core, out.active_expert_ids),
            })

    # The rows above intentionally restore the checkpoint before every query,
    # matching an isolated-input probe. This additional path keeps the cortical
    # state across successive gold-prefix tokens, which is closer to the joint
    # training loop and can explain sparse training spikes without pretending
    # that reset-per-token measurements are equivalent.
    sequential_rows = []
    sequential_training_rows = []
    sequential_source = None
    if unique_training_rows and args.sequential_train_tokens > 0:
        row = next(iter(unique_training_rows.values()))
        query_text = str(row.get("prompt", ""))
        response_ids = core.encode_text(str(row.get("response", "")))
        if query_text and response_ids:
            sequential_source = query_text
            targets = [*response_ids, core.eos_token_id]
            stop = min(len(targets), args.sequential_train_tokens)
            for learning_enabled, destination in ((False, sequential_rows),
                                                  (True, sequential_training_rows)):
                core.load_language_dynamic_state(dynamic_state)
                q_raw = core.compute_stimulus_vec64(core.encode_text(query_text))
                q_vec, _, _ = core._prepare_language_query(
                    query_text, q_raw, use_ngrams=core.use_ngrams)
                for position in range(stop):
                    prefix_ids = targets[:position]
                    _, out, l5, _ = core._language_token_components(
                        q_vec, prefix_ids, position, full_cortical_context=True,
                        cortical_learning=learning_enabled)
                    spikes = out.combined_spikes.detach().float()
                    features = core.spiking_language_loop.last_features.detach().float()
                    destination.append({
                        "position": position,
                        "prefix_text": core.decode_tokens(prefix_ids),
                        "target_surface": core.decode_token(targets[position]),
                        "active_experts": list(out.active_expert_ids),
                        "spikes_nonzero": int(torch.count_nonzero(spikes)),
                        "spikes_sum": float(spikes.sum()),
                        "l5_norm": float(l5.detach().float().norm()),
                        "spiking_feature_norm": float(features.norm()),
                        "columns": _column_stats(core, out.active_expert_ids),
                    })

    # The generation fast path advances one 1 ms cortical tick per token,
    # while ordinary presentation accumulates ticks_per_token evidence. Hold
    # the sensory vector fixed to distinguish a silent/dead path from a path
    # that merely needs temporal integration to reach threshold.
    core.load_language_dynamic_state(dynamic_state)
    temporal_rows = []
    temporal_checkpoints = {1, 4, 16, 64}
    last_out = None
    temporal_started = time.perf_counter()
    for step in range(1, max(temporal_checkpoints) + 1):
        last_out = core._inference_cortical_step(token_input, concepts=concepts)
        if step in temporal_checkpoints:
            spikes = last_out.combined_spikes.detach().float()
            l5 = last_out.combined_l5_drive.detach().float()
            temporal_rows.append({
                "fast_ticks": step,
                "spikes_nonzero": int(torch.count_nonzero(spikes)),
                "spikes_sum": float(spikes.sum()),
                "l5_norm": float(l5.norm()),
                "elapsed_seconds_cumulative": round(
                    time.perf_counter() - temporal_started, 4),
                "columns": _column_stats(core, last_out.active_expert_ids),
            })

    # A direct full-path control uses the same input and starts from the same
    # checkpoint state, but lets the organism's configured per-token dwell run.
    core.load_language_dynamic_state(dynamic_state)
    full_started = time.perf_counter()
    full_out = core.life.present(core, token_input, concepts=concepts)
    full_elapsed = time.perf_counter() - full_started
    full_spikes = full_out.combined_spikes.detach().float()
    full_l5 = full_out.combined_l5_drive.detach().float()
    full_path = {
        "ticks_per_token": int(core.life.cfg.ticks_per_token),
        "spikes_nonzero": int(torch.count_nonzero(full_spikes)),
        "spikes_sum": float(full_spikes.sum()),
        "l5_norm": float(full_l5.norm()),
        "elapsed_seconds": round(full_elapsed, 4),
        "active_expert_ids": list(full_out.active_expert_ids),
        "columns": _column_stats(core, full_out.active_expert_ids),
    }

    structural_probe = None
    if assistant is not None:
        # Exercise the exact production component builder at the previously
        # problematic punctuation-free relative-clause boundary. Restrict the
        # token pool to a few known surfaces so this measures BA44 wiring,
        # rather than an unrelated full-vocabulary search.
        core.load_language_dynamic_state(dynamic_state)
        core.ba44_syntax_enabled = True
        probe_prefix = core.encode_text("The company who's stated goals")
        probe_candidates = []
        for surface in (" include", " he", " then", " who"):
            ids = core.encode_text(surface)
            if ids:
                probe_candidates.append(int(ids[0]))
        probe_candidates.append(int(core.eos_token_id))
        probe_candidates = list(dict.fromkeys(probe_candidates))
        for token_id in probe_candidates:
            core.dendritic_plateau_readout._ensure_token_col(token_id)
        core.spiking_language_loop.ensure_tokens(probe_candidates)
        probe_cols = [core.dendritic_plateau_readout.tok_to_col[token_id]
                      for token_id in probe_candidates]
        probe_query = core.compute_stimulus_vec64(core.encode_text(
            "What do the company's stated goals include?"))
        probe_context, probe_state = core.ba44_syntax_bridge.snn_frame_context(
            probe_query, probe_prefix, core.decode_token, core.get_vec64)
        frame_transition_trajectory = []
        for suffix in ("", " include"):
            transition_prefix = core.encode_text("The company who's stated goals" + suffix)
            _, transition_state = core.ba44_syntax_bridge.snn_frame_context(
                probe_query, transition_prefix, core.decode_token, core.get_vec64)
            frame_transition_trajectory.append({
                "prefix": core.decode_tokens(transition_prefix),
                "stack_depth": int(transition_state["stack_depth"]),
                "closure_ready": bool(transition_state["closure_ready"]),
                "parent_frame_open": bool(transition_state["parent_frame_open"]),
                "learned_pop_transitions": int(
                    transition_state.get("frame_policy_learned_pop_transitions", 0)),
                "symbolic_pop_transitions": int(
                    transition_state.get("frame_policy_symbolic_pop_transitions", 0)),
                "max_POP_probability": float(
                    transition_state.get("frame_policy_max_POP_probability", 0.0)),
                "learned_push_transitions": int(
                    transition_state.get("frame_policy_learned_push_transitions", 0)),
                "symbolic_push_transitions": int(
                    transition_state.get("frame_policy_symbolic_push_transitions", 0)),
                "max_PUSH_probability": float(
                    transition_state.get("frame_policy_max_PUSH_probability", 0.0)),
            })
        started = time.perf_counter()
        components, probe_out, probe_l5, aligned_candidates = core._language_token_components(
            probe_query, probe_prefix, len(probe_prefix), candidate_cols=probe_cols,
            syntax_context=probe_context, syntax_state=probe_state,
            full_cortical_context=bool(probe_state.get("stack_depth", 0) > 0))
        raw_logits = sum(components.values())
        adjusted_logits, syntax_report = core.ba44_syntax_bridge.modulate_snn_candidates(
            probe_query, probe_prefix, aligned_candidates, raw_logits,
            core.decode_token, core.get_vec64,
            spiking_logits=components.get("spiking"), frame_state=probe_state,
            active_context=probe_context)
        structural_probe = {
            "prefix": core.decode_tokens(probe_prefix),
            "punctuation_free_frame_trajectory": frame_transition_trajectory,
            "frame_state": probe_state,
            "candidate_surfaces": [core.decode_token(token_id) for token_id in aligned_candidates],
            "candidate_ids": [int(token_id) for token_id in aligned_candidates],
            "full_path_elapsed_seconds": round(time.perf_counter() - started, 4),
            "spikes_nonzero": int(torch.count_nonzero(probe_out.combined_spikes)),
            "spikes_sum": float(probe_out.combined_spikes.detach().float().sum()),
            "l5_norm": float(probe_l5.detach().float().norm()),
            "spiking_logits_norm": float(components["spiking"].detach().float().norm()),
            "max_structural_logit_delta": float((adjusted_logits - raw_logits).abs().max()),
            "syntax_report": syntax_report,
        }

    # The chemistry A/B above deliberately drives the organism away from its
    # checkpoint state. Pair the SNN liveness test with that unmodified state
    # too; otherwise Ado/metabolic suppression could be mistaken for a dead
    # BA44/SNN route.
    reference_scale_rows = []
    for scale in (0.0, 1.0, 8.0, 64.0, 256.0, 1024.0):
        core.load_language_dynamic_state(reference_dynamic_state)
        out = core._inference_cortical_step(token_input * scale, concepts=concepts)
        reference_scale_rows.append({
            "input_scale": scale,
            "active_experts": list(out.active_expert_ids),
            "spikes_nonzero": int(torch.count_nonzero(out.combined_spikes)),
            "spikes_sum": float(out.combined_spikes.detach().float().sum()),
            "l5_norm": float(out.combined_l5_drive.detach().float().norm()),
            "spiking_feature_norm": float(
                core.spiking_language_loop.cortical_features(out).detach().float().norm()),
            "columns": _column_stats(core, out.active_expert_ids),
        })

    reference_sequential_rows = []
    if unique_training_rows and args.sequential_train_tokens > 0:
        row = next(iter(unique_training_rows.values()))
        query_text = str(row.get("prompt", ""))
        response_ids = core.encode_text(str(row.get("response", "")))
        if query_text and response_ids:
            core.load_language_dynamic_state(reference_dynamic_state)
            q_raw = core.compute_stimulus_vec64(core.encode_text(query_text))
            q_vec, _, _ = core._prepare_language_query(
                query_text, q_raw, use_ngrams=core.use_ngrams)
            targets = [*response_ids, core.eos_token_id]
            for position in range(min(len(targets), args.sequential_train_tokens)):
                prefix_ids = targets[:position]
                _, out, l5, _ = core._language_token_components(
                    q_vec, prefix_ids, position, full_cortical_context=True,
                    cortical_learning=False)
                spikes = out.combined_spikes.detach().float()
                features = core.spiking_language_loop.last_features.detach().float()
                reference_sequential_rows.append({
                    "position": position,
                    "prefix_text": core.decode_tokens(prefix_ids),
                    "target_surface": core.decode_token(targets[position]),
                    "active_experts": list(out.active_expert_ids),
                    "spikes_nonzero": int(torch.count_nonzero(spikes)),
                    "spikes_sum": float(spikes.sum()),
                    "l5_norm": float(l5.detach().float().norm()),
                    "spiking_feature_norm": float(features.norm()),
                    "columns": _column_stats(core, out.active_expert_ids),
                })

    print(json.dumps({
        "schema": "ziwago.chemistry_ba44_liveness.v1",
        "weights": "fresh_current_architecture" if args.checkpoint is None else "loaded_v20_candidate",
        "checkpoint": str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
        "checkpoint_sha256": checkpoint_sha256,
        "pre_probe_sleep_cycle": pre_probe_sleep,
        "input": {"prompt": prompt, "prefix": prefix_text,
                  "candidate_count": len(candidate_ids),
                  "candidate_ids_identical": chemistry_runs["on"]["candidate_ids"]
                  == chemistry_runs["off"]["candidate_ids"]},
        "chemistry_reference_gains": baseline_gains,
        "chemistry_checkpoint_state_axes": reference_chemistry_axes,
        "chemistry_driven_state": driven_state,
        "chemistry_ab": {
            "runs": chemistry_runs,
            "shared_candidate_count": len(shared),
            "same_argmax": chemistry_runs["on"]["argmax_token_id"]
            == chemistry_runs["off"]["argmax_token_id"],
        },
        "chemistry_path_policy_ab": {
            "runs": path_policy_runs,
            "same_argmax": path_policy_runs["learned_policy_on"]["argmax_token_id"]
            == path_policy_runs["learned_policy_off"]["argmax_token_id"],
            "policy_weight_shape": list(core.chemistry_path_policy_weights.shape),
            "policy_weight_norm": float(core.chemistry_path_policy_weights.detach().float().norm()),
            "policy_tensor_bytes": int(core.chemistry_path_policy_weights.numel()
                                        * core.chemistry_path_policy_weights.element_size()),
            "restore_migration": dict(getattr(core, "restore_migrations", {})).get(
                "chemistry_path_policy"),
        },
        "ba44_input_scale_sweep": scale_rows,
        "ba44_checkpoint_state_scale_sweep": reference_scale_rows,
        "ba44_training_prefix_liveness": {
            "source": str(training_path.resolve()),
            "unique_prompts_sampled": min(6, len(unique_training_rows)),
            "positions_per_prompt": 3,
            "rows": training_prefix_rows,
        },
        "ba44_sequential_train_prefix_liveness": {
            "source_prompt": sequential_source,
            "gold_prefix_tokens": len(sequential_rows),
            "persistent_state_across_positions": True,
            "rows": sequential_rows,
        },
        "ba44_sequential_training_mode_liveness": {
            "source_prompt": sequential_source,
            "gold_prefix_tokens": len(sequential_training_rows),
            "persistent_state_across_positions": True,
            "cortical_learning_enabled": True,
            "weights_are_probe_local_and_not_saved": True,
            "rows": sequential_training_rows,
        },
        "ba44_checkpoint_state_sequential_liveness": {
            "source_prompt": (str(next(iter(unique_training_rows.values())).get("prompt", ""))
                              if unique_training_rows else None),
            "gold_prefix_tokens": len(reference_sequential_rows),
            "persistent_state_across_positions": True,
            "cortical_learning_enabled": False,
            "rows": reference_sequential_rows,
        },
        "ba44_temporal_integration": {
            "generation_fast_path_ticks_per_token": 1,
            "repeated_fast_path": temporal_rows,
            "full_present_path": full_path,
        },
        "ba44_structural_transition_probe": structural_probe,
        "chemistry_cost": chemistry_cost,
        "limitations": [
            ("Fresh untrained cortical weights; mechanistic liveness only, not held-out quality."
             if args.checkpoint is None else
             "Loaded candidate weights; mechanistic liveness only, not a comparative quality estimate."),
            "Python heap peak excludes native PyTorch allocator memory; process peak is in limited_run log.",
            "State byte counts are pickle sizes of owner runtime fields, not full organism checkpoint size.",
        ],
    }, ensure_ascii=False, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

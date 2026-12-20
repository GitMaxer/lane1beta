"""Matched-state probe for the one-tick and full-dwell cortical paths.

This module does not construct or load an organism. Call it with an already
initialized core, one fixed sensory vector, and a fixed shortlist. Each arm is
run in its own `core.evaluation_context()`, which restores dynamic state and RNG
before the next arm. Projector scores are reported separately from the rest of
the generation channels.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F


def _cosine_or_none(left: torch.Tensor, right: torch.Tensor) -> Optional[float]:
    if float(left.norm()) <= 0.0 or float(right.norm()) <= 0.0:
        return None
    return float(F.cosine_similarity(left, right, dim=0).item())


def _run_arm(core, x: torch.Tensor, candidate_ids: Sequence[int],
             concepts: Optional[List[str]], full_dwell: bool,
             spike_permutation_shift: int, target_token_id: Optional[int],
             route_lock_ids: Optional[Sequence[int]] = None) -> Dict[str, object]:
    life = core.life
    loop = core.spiking_language_loop
    with core.evaluation_context():
        tick_diagnostics = []
        if full_dwell:
            out = life.present(core, x, concepts=concepts, plastic_override=False,
                               route_lock_ids=(list(route_lock_ids)
                                               if route_lock_ids is not None else None),
                               tick_diagnostics=tick_diagnostics)
            ticks = int(life.cfg.ticks_per_token)
        else:
            out = life.present_fast(core, x, concepts=concepts)
            ticks = 1

        features = loop.cortical_features(out, mode="normal")
        n_spikes = int(loop.n_spikes)
        spike_block, l5_block = features[:n_spikes], features[n_spikes:]
        if spike_block.numel() != n_spikes or l5_block.numel() != int(loop.n_l5):
            raise ValueError("Cortical feature block dimensions changed")

        columns = torch.tensor(
            [loop.token_to_col[int(token_id)] for token_id in candidate_ids],
            dtype=torch.long, device=loop.w_projector.device)
        weights = loop.w_projector.index_select(1, columns).to(features)
        scores = features @ weights

        phase1_fields = (
            "spike_fraction", "threshold_mean", "threshold_base_mean",
            "threshold_eff_mean", "soma_voltage_mean", "soma_voltage_pre_reset_mean",
            "soma_voltage_pre_reset_p99", "soma_threshold_gap_mean",
            "soma_threshold_near_fraction", "basal_input_mean",
            "excitatory_synaptic_conductance_mean",
            "inhibitory_synaptic_conductance_mean", "ei_conductance_ratio",
            "background_event_count", "local_sigma", "ach", "a1_gain",
        )
        column_dynamics = []
        for column_id in out.active_expert_ids:
            column = core.moe_cortex.columns[int(column_id)]
            stats = getattr(column, "last_phase1_stats", {})
            column_dynamics.append({
                "column_id": int(column_id),
                **{key: stats.get(key) for key in phase1_fields},
            })
        if not full_dwell:
            spike_values = out.combined_spikes.detach().float()
            l5_values = out.combined_l5_drive.detach().float()
            tick_diagnostics.append({
                "tick_index": 0,
                "active_expert_ids": [int(i) for i in out.active_expert_ids],
                "combined_spike_nonzero_count": int(torch.count_nonzero(spike_values)),
                "combined_spike_fraction": float((spike_values != 0).float().mean()),
                "l5_norm": float(l5_values.norm()),
                "columns": column_dynamics,
            })

        permutation = torch.roll(
            torch.arange(n_spikes, device=features.device),
            shifts=int(spike_permutation_shift) % max(1, n_spikes))
        permuted_features = torch.cat(
            (spike_block.index_select(0, permutation), l5_block), dim=0)
        permuted_scores = permuted_features @ weights
        if not torch.equal(permuted_features[n_spikes:], l5_block):
            raise RuntimeError("Spike permutation changed the L5 feature block")

        target_position = (None if target_token_id is None else
                           list(candidate_ids).index(int(target_token_id)))
        nll = (None if target_position is None else
               float(-torch.log_softmax(scores, dim=0)[target_position].item()))
        permuted_nll = (None if target_position is None else
                        float(-torch.log_softmax(permuted_scores, dim=0)[target_position].item()))
        score_ids = [int(token_id) for token_id in candidate_ids]
        feature_copy = features.detach().float().cpu().clone()
        result = {
            "mode": "full_dwell" if full_dwell else "present_fast",
            "ticks": ticks,
            "phase_after": str(getattr(core.chemistry, "phase", "unknown")),
            "active_expert_ids": [int(i) for i in out.active_expert_ids],
            "route_lock_ids": ([int(i) for i in route_lock_ids]
                               if route_lock_ids is not None else None),
            "tick_diagnostics": tick_diagnostics,
            "gating_weights": [float(out.gating_weights[int(i)].item())
                               for i in out.active_expert_ids],
            "column_dynamics": column_dynamics,
            "candidate_ids": score_ids,
            "projector_scores": [float(value) for value in scores.detach().cpu()],
            "projector_top1": score_ids[int(scores.argmax().item())],
            "projector_top1_margin": float(
                (scores.topk(min(2, int(scores.numel()))).values[0]
                 - scores.topk(min(2, int(scores.numel()))).values[-1]).item()
            ) if scores.numel() > 1 else 0.0,
            "spike_permutation_scores": [float(value) for value in permuted_scores.detach().cpu()],
            "spike_permutation_top1": score_ids[int(permuted_scores.argmax().item())],
            "spike_permutation_changed_top1": bool(
                scores.argmax().item() != permuted_scores.argmax().item()),
            "spike_permutation_score_l2": float((scores - permuted_scores).norm().item()),
            "spike_permutation_preserved_l5": True,
            "spike_permutation_preserved_feature_norm": bool(torch.allclose(
                features.norm(), permuted_features.norm(), atol=1e-7, rtol=1e-6)),
            "spike_feature_norm": float(spike_block.norm().item()),
            "l5_feature_norm": float(l5_block.norm().item()),
            "feature_norm": float(features.norm().item()),
            "raw_spike_norm": float(loop.last_raw_spike_norm),
            "raw_l5_norm": float(loop.last_raw_l5_norm),
            "target_nll": nll,
            "spike_permutation_target_nll": permuted_nll,
            "_feature_vector": feature_copy,
        }
    return result


def matched_state_spike_path_probe(
    core,
    x: torch.Tensor,
    candidate_ids: Sequence[int],
    *,
    concepts: Optional[List[str]] = None,
    target_token_id: Optional[int] = None,
    spike_permutation_shift: int = 1,
) -> Dict[str, object]:
    """Compare `present_fast` with production full dwell from identical state.

    The fixed shortlist scores only `SpikingLanguageLoop.w_projector`; it does
    not replace or claim to measure the complete generation logit fusion.
    `evaluation_context()` restores the full core state, component generators,
    and global RNG between arms. Full dwell uses the production
    `IntegratedOrganism.present()` path and its configured tick count.
    """
    if not isinstance(x, torch.Tensor) or not bool(torch.isfinite(x).all()):
        raise ValueError("x must be a finite torch tensor")
    if not hasattr(core, "evaluation_context") or not hasattr(core, "life"):
        raise ValueError("core must expose evaluation_context() and IntegratedOrganism life")
    ids = [int(token_id) for token_id in candidate_ids]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("candidate_ids must be a nonempty unique shortlist")
    if target_token_id is not None and int(target_token_id) not in ids:
        raise ValueError("target_token_id must be in the fixed shortlist")
    loop = core.spiking_language_loop
    missing = [token_id for token_id in ids if token_id not in loop.token_to_col]
    if missing:
        raise ValueError(f"shortlist tokens are absent from the trained projector: {missing[:8]}")
    if int(getattr(loop, "n_spikes", 0)) <= 1:
        raise ValueError("spike block must contain at least two features to permute")

    x_copy = x.detach().float().clone()
    fast = _run_arm(core, x_copy, ids, concepts, False,
                    spike_permutation_shift, target_token_id)
    # Lock all full-dwell ticks to the fast arm's actual active set. Without
    # this, the two APIs can route the same input to different columns, making
    # their feature difference uninterpretable as a dwell effect.
    full = _run_arm(core, x_copy, ids, concepts, True,
                    spike_permutation_shift, target_token_id,
                    route_lock_ids=fast["active_expert_ids"])
    fast_features = fast.pop("_feature_vector")
    full_features = full.pop("_feature_vector")
    n_spikes = int(loop.n_spikes)
    fast_spikes, full_spikes = fast_features[:n_spikes], full_features[:n_spikes]
    fast_l5, full_l5 = fast_features[n_spikes:], full_features[n_spikes:]
    return {
        "state_policy": "each arm starts from the same evaluation_context snapshot and RNG",
        "shortlist_fixed": True,
        "scoring_scope": "SpikingLanguageLoop.w_projector only",
        "full_dwell_tick_count": int(core.life.cfg.ticks_per_token),
        "route_ids_match": fast["active_expert_ids"] == full["active_expert_ids"],
        "feature_similarity": {
            "all_cosine": _cosine_or_none(fast_features, full_features),
            "spike_cosine": _cosine_or_none(fast_spikes, full_spikes),
            "l5_cosine": _cosine_or_none(fast_l5, full_l5),
            "all_relative_l2": float((fast_features - full_features).norm()
                                      / max(1e-12, float(fast_features.norm()))),
            "l5_relative_l2": float((fast_l5 - full_l5).norm()
                                     / max(1e-12, float(fast_l5.norm()))),
        },
        "arms": {"present_fast": fast, "full_dwell": full},
    }

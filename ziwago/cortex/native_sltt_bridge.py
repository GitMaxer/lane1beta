"""Opt-in bridge from exact native ZoneEventFrame captures to SLTTFullMeshTrainer.

Prevents the causal_afferents / synthetic-drive mismatch: every spike tensor,
zone weight vector, and chemical modulation value (ACh, prediction error) is
taken verbatim from ordered native ``ZoneEventFrame`` snapshots. Outputs are
strictly ``NOT_ACCEPTED`` candidate bundles pinned to frame tick IDs and never
mutate a living organism.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .sltt_mesh_trainer import SLTTFullMeshTrainer


def frames_to_sltt_tensors(
    frames: Sequence,
    *,
    n_zones: Optional[int] = None,
    n_population: Optional[int] = None,
    device: Optional[torch.device | str] = None,
) -> Dict[str, object]:
    """Validate and pack ordered native ``ZoneEventFrame`` snapshots for SLTT.

    Returns dict with keys:
      - ``spikes_seq``: float tensor ``[T, Z, B, P]``
      - ``zone_weights_seq``: float tensor ``[T, Z]``
      - ``ach_seq``: tuple of floats (length ``T``, default ``0.5`` if frame has no chemistry)
      - ``pe_mean_seq``: tuple of floats (length ``T``, default ``0.0`` if absent)
      - ``tick_ids``: tuple of strictly increasing ints (length ``T``)
      - ``provenance``: ``"exact_native_zone_event_frames"``
    """
    if not frames:
        raise ValueError("frames must be non-empty")

    tick_ids: List[int] = []
    spikes_list: List[torch.Tensor] = []
    zw_list: List[torch.Tensor] = []
    ach_list: List[float] = []
    pe_list: List[float] = []

    ref_shape: Optional[Tuple[int, int, int]] = None
    for frame in frames:
        tick_id = getattr(frame, "tick_id", None)
        if type(tick_id) is not int or tick_id < 0:
            raise ValueError(f"Expected non-negative int tick_id, got {tick_id!r}")
        if tick_ids and tick_id <= tick_ids[-1]:
            raise ValueError(
                f"ZoneEventFrame tick_id must be strictly increasing ({tick_ids[-1]} -> {tick_id})"
            )

        sp = getattr(frame, "spikes_by_zone", None)
        zw = getattr(frame, "zone_weights", None)
        if not torch.is_tensor(sp) or sp.ndim != 3:
            raise ValueError("frame.spikes_by_zone must be a 3D tensor [Z, B, P]")
        if not torch.is_tensor(zw) or zw.ndim != 1 or zw.shape[0] != sp.shape[0]:
            raise ValueError("frame.zone_weights must be a 1D tensor [Z] matching spikes_by_zone")
        sp_f = sp.detach().float()
        zw_f = zw.detach().float()
        if not bool(torch.isfinite(sp_f).all()) or not bool(torch.isfinite(zw_f).all()):
            raise ValueError(f"Non-finite spikes_by_zone or zone_weights at tick {tick_id}")
        if bool((zw_f < 0.0).any()):
            raise ValueError(f"Negative zone_weights at tick {tick_id}")

        shape = (int(sp_f.shape[0]), int(sp_f.shape[1]), int(sp_f.shape[2]))
        if n_zones is not None and shape[0] != int(n_zones):
            raise ValueError(f"Expected {n_zones} zones, got {shape[0]} at tick {tick_id}")
        if n_population is not None and shape[2] != int(n_population):
            raise ValueError(f"Expected population {n_population}, got {shape[2]} at tick {tick_id}")
        if ref_shape is None:
            ref_shape = shape
        elif shape != ref_shape:
            raise ValueError(f"Inconsistent frame shape {shape} vs {ref_shape} at tick {tick_id}")

        chem = getattr(frame, "chemistry", None)
        if chem is not None and isinstance(getattr(chem, "global_state", None), dict) and "ach" in chem.global_state:
            ach_val = float(chem.global_state["ach"])
        elif chem is not None and hasattr(chem, "ach"):
            ach_t = torch.as_tensor(chem.ach, dtype=torch.float32)
            ach_val = float(ach_t.mean().item()) if ach_t.numel() else 0.5
        else:
            ach_val = 0.5
        if not math.isfinite(ach_val):
            raise ValueError(f"Non-finite chemistry.ach at tick {tick_id}")

        pe = getattr(frame, "prediction_error_by_zone", None)
        if torch.is_tensor(pe) and pe.numel() > 0:
            pe_val = float(pe.detach().float().abs().mean().item())
            if not math.isfinite(pe_val):
                raise ValueError(f"Non-finite prediction_error_by_zone at tick {tick_id}")
        else:
            pe_val = 0.0

        tick_ids.append(tick_id)
        spikes_list.append(sp_f)
        zw_list.append(zw_f)
        ach_list.append(max(0.0, min(1.0, ach_val)))
        pe_list.append(max(0.0, min(1.0, pe_val)))

    spikes_seq = torch.stack(spikes_list, dim=0)
    zw_seq = torch.stack(zw_list, dim=0)
    if device is not None:
        spikes_seq = spikes_seq.to(device=device)
        zw_seq = zw_seq.to(device=device)
    return {
        "spikes_seq": spikes_seq,
        "zone_weights_seq": zw_seq,
        "ach_seq": tuple(ach_list),
        "pe_mean_seq": tuple(pe_list),
        "tick_ids": tuple(tick_ids),
        "provenance": "exact_native_zone_event_frames",
    }


def fit_sltt_from_native_frames(
    trainer: SLTTFullMeshTrainer,
    frames: Sequence,
    targets: torch.Tensor,
    *,
    lr: float = 0.05,
    device: Optional[torch.device | str] = None,
) -> Dict[str, object]:
    """Fit ``SLTTFullMeshTrainer`` on exact native frames and emit a staged candidate.

    Always returns ``status="NOT_ACCEPTED"`` so callers must pass exact-organism
    ``trainer_handoff`` staged evaluation gates before any reintegration.
    """
    if not isinstance(trainer, SLTTFullMeshTrainer):
        raise TypeError("trainer must be an SLTTFullMeshTrainer")
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError("lr must be finite and positive")

    target_device = next(trainer.parameters()).device if device is None else torch.device(device)
    packed = frames_to_sltt_tensors(
        frames,
        n_zones=trainer.n_zones,
        n_population=trainer.n_population,
        device=target_device,
    )
    spikes_seq: torch.Tensor = packed["spikes_seq"]  # type: ignore[assignment]
    zw_seq: torch.Tensor = packed["zone_weights_seq"]  # type: ignore[assignment]
    ach_seq: Tuple[float, ...] = packed["ach_seq"]  # type: ignore[assignment]
    pe_seq: Tuple[float, ...] = packed["pe_mean_seq"]  # type: ignore[assignment]
    tick_ids: Tuple[int, ...] = packed["tick_ids"]  # type: ignore[assignment]

    t_len, _, batch, _ = spikes_seq.shape
    tgt = torch.as_tensor(targets, dtype=torch.long, device=target_device)
    if tgt.shape != (t_len, batch):
        raise ValueError(f"Expected targets shape {(t_len, batch)}, got {tuple(tgt.shape)}")

    opt = torch.optim.AdamW(trainer.parameters(), lr=float(lr))
    state = spikes_seq.new_zeros((batch, trainer.n_population))
    losses: List[float] = []
    for t in range(t_len):
        opt.zero_grad(set_to_none=True)
        logits, state = trainer.step_sltt(
            spikes_seq[t],
            zw_seq[t],
            state,
            ach=ach_seq[t],
            pe_mean=pe_seq[t],
        )
        loss = F.cross_entropy(logits, tgt[t])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainer.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            norms = trainer.projector.norm(dim=0, keepdim=True).clamp_min(1e-12)
            trainer.projector.div_(norms)
        losses.append(float(loss.detach().item()))

    return {
        "status": "NOT_ACCEPTED",
        "provenance": packed["provenance"],
        "tick_ids": tick_ids,
        "ach_seq": ach_seq,
        "pe_mean_seq": pe_seq,
        "metrics": {
            "steps": float(t_len),
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "loss_mean": sum(losses) / len(losses),
        },
        "candidates": trainer.export_candidates(),
    }

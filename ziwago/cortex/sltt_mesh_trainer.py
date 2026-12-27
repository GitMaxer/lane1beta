"""Opt-in SLTT (Spatial Learning Through Time) trainer over full-width NeuroMesh.

Replaces the 64-group pool-before-max approximation with full ``Z x P`` sparse
edge dynamics (e.g. ``16 x 1024 x K=4`` = 65,536 edges — cheap on T4 GPU).
Detaches temporal state between steps (SLTT, Meng et al. 2023) for O(1) memory
in time, optimizing native ``zone_connection_weights``,
``recurrent_connection_weights``, and ``w_projector`` directly with simplex
preservation and straight-through surrogate gradients.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _FastSigmoidHeaviside(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, slope: float = 10.0) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.slope = slope
        return (x > 0.0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        s = ctx.slope
        surrogate = 1.0 / (1.0 + (s * x).abs()).square()
        return grad_output * surrogate, None


def _row_positive_simplex(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = logits.masked_fill(~mask, -torch.inf)
    has_edge = mask.any(dim=-1, keepdim=True)
    safe = torch.where(has_edge, masked, torch.zeros_like(masked))
    return safe.softmax(dim=-1) * mask


class SLTTFullMeshTrainer(nn.Module):
    """Full-resolution detached trainer targeting native CorticalSynapticMesh + SLL."""

    def __init__(self, mesh, loop, *, competition_mode: str = "wta",
                 coincidence_gain: float = 0.25,
                 integration_mode: str = "max",
                 logit_scale: float = 8.0,
                 surrogate_slope: float = 10.0):
        super().__init__()
        if competition_mode not in ("wta", "coincidence_top2"):
            raise ValueError(f"Unknown competition_mode: {competition_mode!r}")
        if integration_mode not in ("max", "gated_blend"):
            raise ValueError(f"Unknown integration_mode: {integration_mode!r}")
        if not math.isfinite(logit_scale) or logit_scale <= 0.0:
            raise ValueError("logit_scale must be finite and positive")
        self.n_zones = int(mesh.n_zones)
        self.n_population = int(mesh.n_population)
        self.k = int(mesh.connections_per_source)
        self.competition_mode = competition_mode
        self.coincidence_gain = float(coincidence_gain)
        self.integration_mode = integration_mode
        self.logit_scale = float(logit_scale)
        self.surrogate_slope = float(surrogate_slope)
        self.base_retention = float(mesh.base_retention)

        zw = mesh.zone_connection_weights.detach().float().clone()
        rw = mesh.recurrent_connection_weights.detach().float().clone()
        self.register_buffer("zone_targets", mesh.zone_targets.detach().long().clone())
        self.register_buffer("recurrent_targets", mesh.recurrent_targets.detach().long().clone())
        self.register_buffer("zone_mask", zw > 0.0)
        self.register_buffer("rec_mask", rw > 0.0)
        self.zone_logits = nn.Parameter(zw.clamp_min(1e-30).log())
        self.rec_logits = nn.Parameter(rw.clamp_min(1e-30).log())

        self.register_buffer("encoder", loop.mesh_vector_encoder.detach().float().clone())
        self.register_buffer("temporal", loop.temporal_encoder.detach().float().clone())
        self.d_features = int(loop.d_features)
        self.projector = nn.Parameter(loop.w_projector.detach().float().clone())

    def native_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            _row_positive_simplex(self.zone_logits, self.zone_mask),
            _row_positive_simplex(self.rec_logits, self.rec_mask),
        )

    def step_sltt(self, spikes_by_zone: torch.Tensor, zone_weights: torch.Tensor,
                  prev_state: torch.Tensor, *, ach: float = 0.5,
                  pe_mean: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
        """One full-width ``Z x P`` forward step with detached temporal recurrence."""
        batch = spikes_by_zone.shape[1]
        zw, rw = self.native_weights()
        state = prev_state.detach()

        # Exact full-resolution sparse projection (no pooling before max!).
        projected = spikes_by_zone.new_zeros((self.n_zones, batch, self.n_population))
        src_vals = spikes_by_zone.unsqueeze(-1) * zw.unsqueeze(1)
        idx = self.zone_targets.unsqueeze(1).expand(self.n_zones, batch, self.n_population, self.k)
        projected.scatter_add_(2, idx.reshape(self.n_zones, batch, -1), src_vals.reshape(self.n_zones, batch, -1))
        qualified = projected * zone_weights.clamp_min(0.0).view(self.n_zones, 1, 1)

        if self.competition_mode == "coincidence_top2" and self.n_zones >= 2:
            top2_vals, _ = qualified.topk(2, dim=0)
            best1, best2 = top2_vals[0], top2_vals[1]
            winner = best1 + self.coincidence_gain * torch.sqrt((best1 * best2).clamp_min(1e-12))
        else:
            winner = qualified.max(dim=0).values

        rec_field = spikes_by_zone.new_zeros((batch, self.n_population))
        rec_vals = state.unsqueeze(-1) * rw.unsqueeze(0)
        rec_idx = self.recurrent_targets.unsqueeze(0).expand(batch, self.n_population, self.k)
        rec_field.scatter_add_(1, rec_idx.reshape(batch, -1), rec_vals.reshape(batch, -1))
        retention = max(0.35, min(0.92, self.base_retention * (0.75 + 0.5 * ach)))
        recurrent = retention * (0.85 * state + 0.15 * rec_field)

        fired_gate = _FastSigmoidHeaviside.apply(winner, self.surrogate_slope)
        if self.integration_mode == "gated_blend":
            alpha_t = max(0.15, min(0.95, 0.35 + 0.40 * max(0.0, min(1.0, ach)) + 0.25 * max(0.0, min(1.0, pe_mean))))
            blended = ((1.0 - alpha_t) * recurrent + alpha_t * winner).clamp(0.0, 2.0)
            activity = fired_gate * blended + (1.0 - fired_gate) * recurrent.clamp(0.0, 2.0)
        else:
            activity = torch.maximum(winner, recurrent).clamp(0.0, 2.0)

        latent = (activity @ self.encoder) @ self.temporal
        direction = F.normalize(latent, dim=-1, eps=1e-6)
        rate = activity.abs().mean(dim=-1, keepdim=True) * (1.0 / 4.0)
        if self.d_features == 516:
            # Aligns with 516D SLL layout (4x128 pattern + 4 rate coordinates).
            features = torch.cat((direction.repeat(1, 4), rate.repeat(1, 4)), dim=-1)
        else:
            features = torch.cat((direction, rate), dim=-1)
            if features.shape[-1] < self.d_features:
                features = F.pad(features, (0, self.d_features - features.shape[-1]))
            else:
                features = features[:, :self.d_features]
        logits = self.logit_scale * (features @ self.projector)
        return logits, activity.detach()

    @torch.no_grad()
    def evaluate_sequence(self, spikes_seq: torch.Tensor, zone_weights_seq: torch.Tensor,
                          targets: torch.Tensor, *,
                          ach_seq: tuple[float, ...] | list[float] | None = None,
                          pe_seq: tuple[float, ...] | list[float] | None = None) -> dict[str, object]:
        """Frozen full-sequence forward loss evaluation (no input/target order confound)."""
        if spikes_seq.ndim != 4 or spikes_seq.shape[1] != self.n_zones or spikes_seq.shape[3] != self.n_population:
            raise ValueError("Expected spikes_seq shape [T, Z, B, P]")
        t_len, _, batch, _ = spikes_seq.shape
        state = spikes_seq.new_zeros((batch, self.n_population))
        per_tick: list[float] = []
        for t in range(t_len):
            ach_t = 0.5 if ach_seq is None else float(ach_seq[t])
            pe_t = 0.0 if pe_seq is None else float(pe_seq[t])
            logits, state = self.step_sltt(spikes_seq[t], zone_weights_seq[t], state, ach=ach_t, pe_mean=pe_t)
            per_tick.append(float(F.cross_entropy(logits, targets[t]).item()))
        return {"losses": per_tick, "loss_mean": sum(per_tick) / max(1, len(per_tick))}

    def fit_sequence_sltt(self, spikes_seq: torch.Tensor, zone_weights_seq: torch.Tensor,
                          targets: torch.Tensor, *, lr: float = 0.01,
                          epochs: int = 1, accumulate_ticks: bool = True,
                          ach_seq: tuple[float, ...] | list[float] | None = None,
                          pe_seq: tuple[float, ...] | list[float] | None = None) -> dict[str, object]:
        """Optimize ``[T, Z, B, P]`` sequence with O(1) temporal backward memory.

        ``accumulate_ticks=True`` (default after T4 Phase 6 oscillation receipt)
        accumulates ``(loss / T).backward()`` across all ticks before a single
        AdamW step per epoch, eliminating target-transition overshoot (8.6-11.7
        spikes seen with per-tick online stepping at lr=0.05).
        """
        if spikes_seq.ndim != 4 or spikes_seq.shape[1] != self.n_zones or spikes_seq.shape[3] != self.n_population:
            raise ValueError("Expected spikes_seq shape [T, Z, B, P]")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if not math.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be finite and positive")
        t_len, _, batch, _ = spikes_seq.shape
        before = self.evaluate_sequence(spikes_seq, zone_weights_seq, targets, ach_seq=ach_seq, pe_seq=pe_seq)
        opt = torch.optim.AdamW(self.parameters(), lr=float(lr))
        losses: list[float] = []
        for _ in range(epochs):
            state = spikes_seq.new_zeros((batch, self.n_population))
            if accumulate_ticks:
                opt.zero_grad(set_to_none=True)
            for t in range(t_len):
                if not accumulate_ticks:
                    opt.zero_grad(set_to_none=True)
                ach_t = 0.5 if ach_seq is None else float(ach_seq[t])
                pe_t = 0.0 if pe_seq is None else float(pe_seq[t])
                logits, state = self.step_sltt(spikes_seq[t], zone_weights_seq[t], state, ach=ach_t, pe_mean=pe_t)
                loss = F.cross_entropy(logits, targets[t])
                (loss / float(t_len) if accumulate_ticks else loss).backward()
                if not accumulate_ticks:
                    torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                    opt.step()
                    with torch.no_grad():
                        norms = self.projector.norm(dim=0, keepdim=True).clamp_min(1e-12)
                        self.projector.div_(norms)
                losses.append(float(loss.detach().item()))
            if accumulate_ticks:
                torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    norms = self.projector.norm(dim=0, keepdim=True).clamp_min(1e-12)
                    self.projector.div_(norms)
        after = self.evaluate_sequence(spikes_seq, zone_weights_seq, targets, ach_seq=ach_seq, pe_seq=pe_seq)
        return {
            "steps": float(t_len * epochs),
            "epochs": float(epochs),
            "accumulate_ticks": bool(accumulate_ticks),
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "loss_mean": sum(losses) / len(losses),
            "mean_loss_before": float(before["loss_mean"]),
            "mean_loss_after": float(after["loss_mean"]),
            "fixed_sequence_loss_before": before["losses"],
            "fixed_sequence_loss_after": after["losses"],
        }

    def export_candidates(self) -> dict[str, dict[str, torch.Tensor]]:
        zw, rw = self.native_weights()
        return {
            "mesh": {
                "zone_connection_weights": zw.detach().cpu().clone(),
                "recurrent_connection_weights": rw.detach().cpu().clone(),
            },
            "decoder_sll": {
                "w_projector": self.projector.detach().cpu().clone(),
            },
        }

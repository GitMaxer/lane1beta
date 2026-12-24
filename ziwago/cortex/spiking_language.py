"""Temporal population decoder for the recurrent cortical synaptic mesh."""
from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .moe_cortex import export_runtime_paths, export_runtime_tree, load_runtime_paths, load_runtime_tree


# Transient, single-use forward ownership. Not part of runtime exports or
# checkpoints. At most one outstanding teacher step per live decoder.
_PREDICTIONS = weakref.WeakKeyDictionary()


def _update_projector(weights, features, error, gain, *,
                      optimizer: str = "sgd",
                      weight_decay: float = 0.0,
                      rms_state: Optional[torch.Tensor] = None,
                      rms_decay: float = 0.99,
                      rms_eps: float = 1e-4):
    """Apply one local rank-one update after credit has read the old W.

    Bound each scratch matrix to 4 MiB (or one row). Keep the original
    multiply-then-add order and measure the actual rounded change in W.
    When ``optimizer="rmsprop"``, tracks per-column squared error EMA so
    frequent tokens cannot dominate column norms and collapse argmax.
    """
    x, e = features.to(weights), error.to(weights)
    if optimizer == "rmsprop":
        if rms_state is None or rms_state.shape != (weights.size(1),):
            raise ValueError("rmsprop requires a per-column squared-gradient state")
        col_sq = (x.square().sum() / max(1.0, float(x.numel()))) * e.square()
        rms_state.mul_(rms_decay).add_(col_sq.to(rms_state), alpha=1.0 - rms_decay)
        e_eff = e / (rms_state.to(e).sqrt() + rms_eps)
    elif optimizer == "sgd":
        e_eff = e
    else:
        raise ValueError(f"Unknown projector optimizer: {optimizer!r}")
    rows = max(1, (4 << 20) // (weights.element_size() * weights.size(1)))
    raw, applied = [], []
    # Keep both workspaces bounded by a tile. The same CUDA stream orders
    # reduction before reuse. No tensor from a previous update is retained.
    if weights.is_cuda:
        old_buf = torch.empty_like(weights[:rows])
        outer_buf = torch.empty_like(old_buf)
    decay_factor = 1.0 - float(weight_decay) * float(gain) if weight_decay > 0.0 else 1.0
    for start in range(0, weights.size(0), rows):
        tile = weights[start:start + rows]
        if weights.is_cuda:
            before = old_buf[:len(tile)].copy_(tile)
            update = torch.outer(x[start:start + rows], e_eff, out=outer_buf[:len(tile)])
        else:
            before = tile.clone()
            update = torch.outer(x[start:start + rows], e_eff)
        raw.append(update.norm())
        if decay_factor != 1.0:
            tile.mul_(decay_factor)
        tile.add_(update, alpha=gain)
        applied.append(before.sub_(tile).norm())
        del before, update
    if weights.is_cuda:
        measured = torch.stack([torch.stack(raw).norm(), torch.stack(applied).norm()]).tolist()
        return measured[0] * gain, measured[1]
    return float(torch.stack(raw).norm()) * gain, float(torch.stack(applied).norm())


def _stamp(tensor):
    return (id(tensor), tensor._version)


def _credit_stamp(loop, out, scores):
    frames = tuple(getattr(out, "zone_event_frames", ()))
    code = getattr(loop, "architecture_id", None)
    basis = (tuple(_stamp(loop.role_basis[k]) for k in ("axis", "scale", "center"))
             if code is not None and code in (getattr(loop,"ROLE_PRODUCT",None),getattr(loop,"SCENE",None))
             and isinstance(getattr(loop, "role_basis", None), dict) else ())
    # Onset commits memory only after prediction. Only a continuation
    # consumes that stored observation, so pin its version then.
    if code is not None and code==getattr(loop,"SCENE",None) and not out.language_onset:
        basis+=(_stamp(loop.partner_trace),_stamp(loop.partner_gate))
    if getattr(loop, "decoder_axis", None) is not None:
        basis += (_stamp(loop.decoder_axis),)
    return (tuple(_stamp(t) for t in (loop.last_features, loop.w_projector,
                                      loop.mesh_vector_encoder, loop.temporal_encoder, scores,
                                      loop.last_mesh_vector_bins, loop.last_mesh_population_bins,
                                      loop.last_mesh_population_ticks)),
            tuple(loop.token_ids), loop.mode, loop.last_spike_nonzero,
            code, basis, getattr(loop, "trace_control", None),
            getattr(out, "language_onset", None),
            tuple((id(f), f.tick_id, tuple(_stamp(t) for name in (
                "mesh_activity", "mesh_final_source", "zone_afferents", "spikes_by_zone",
                "mesh_zonal_eligibility", "mesh_recurrent_eligibility")
                if torch.is_tensor(t := getattr(f, name, None)))) for f in frames))


@dataclass(frozen=True)
class MeshVectorFrame:
    """One tick-preserving 256D projection of recurrent mesh population state."""

    tick_id: int
    vector: torch.Tensor  # [mesh_vector_dim]


class SpikingLanguageLoop:
    MODES = frozenset(("normal", "disabled", "shuffled", "constant"))
    requires_prediction_credit = False

    def validate_online_learning(self):
        """Subclasses can reject a representation before a wake wave starts."""

    @property
    def event_extension_dim(self):
        return 0

    def __init__(self, moe_cortex, seed: int = 19, learning_rate: float = 0.1,
                 pool_before_projection: bool = False,
                 projector_optimizer: str = "sgd",
                 projector_weight_decay: float = 0.0,
                 projector_rms_decay: float = 0.99,
                 projector_rms_eps: float = 1e-4,
                 collect_telemetry: bool = False):
        if not isinstance(pool_before_projection, bool):
            raise TypeError("pool_before_projection must be a bool")
        if projector_optimizer not in ("sgd", "rmsprop"):
            raise ValueError(f"Unknown projector_optimizer: {projector_optimizer!r}")
        self.projector_optimizer = projector_optimizer
        self.collect_telemetry = bool(collect_telemetry)
        self.projector_weight_decay = float(projector_weight_decay)
        self.projector_rms_decay = float(projector_rms_decay)
        self.projector_rms_eps = float(projector_rms_eps)
        self._projector_rms_state: Optional[torch.Tensor] = None
        self.moe_cortex = moe_cortex
        # The explicit 256D MeshVectorFrame changes the encoder topology;
        # earlier layouts are rejected rather than partially restored.
        self.architecture_id = "mesh-contextual-v3-mesh-vector-256-rate-profile"
        self.learning_rate = float(learning_rate)
        self.mode = "normal"
        self.learning_enabled = True
        # Optional inference optimization. Keep disabled for legacy checkpoints
        # and preserve it as an explicit runtime/config field when serialized.
        self.pool_before_projection = pool_before_projection
        self.mesh_population_size = int(moe_cortex.neurons_per_column)
        # Retained as a read-only width alias for existing diagnostics.
        self.n_spikes = self.mesh_population_size
        self.mesh_vector_dim = 256
        self.temporal_bins = 4
        self.latent_populations = 128
        self.pattern_feature_dim = self.temporal_bins * self.latent_populations
        self.rate_feature_dim = self.temporal_bins
        # Mesh activity is bounded to [0, 2]. This keeps the full rate block's
        # L2 norm <= 1 without normalizing away its absolute firing-rate scale.
        self.rate_feature_scale = 1.0 / (2.0 * math.sqrt(self.temporal_bins))
        self.generator = torch.Generator().manual_seed(seed)
        # Explicit mesh-population -> vec_t adapter. Time remains on the frame
        # axis; no expert or dwell ticks are pooled before this projection.
        self.mesh_vector_encoder = torch.randn(
            self.mesh_population_size, self.mesh_vector_dim, generator=self.generator
        ) / (self.mesh_population_size ** 0.5)
        # A second learned projection operates on each 256D vec frame.
        self.temporal_encoder = torch.randn(
            self.mesh_vector_dim, self.latent_populations, generator=self.generator
        ) / (self.mesh_vector_dim ** 0.5)
        self.d_features = self.pattern_feature_dim + self.rate_feature_dim
        self.token_ids = []
        self.token_to_col = {}
        self.w_projector = torch.empty(self.d_features, 0)
        self.shuffle_indices = torch.randperm(self.d_features, generator=self.generator)
        self.constant_features = F.normalize(torch.ones(self.d_features), dim=0)
        self.last_features = torch.zeros(self.d_features)
        self.last_mesh_population_ticks = torch.empty(0, self.mesh_population_size)
        self.last_mesh_population_bins = torch.zeros(self.temporal_bins, self.mesh_population_size)
        self.last_mesh_vector_bins = torch.zeros(self.temporal_bins, self.mesh_vector_dim)
        self.last_mesh_vector_tick_ids: tuple[int, ...] = ()
        self.last_token_error = torch.empty(0)
        self.last_apical_error = torch.zeros(self.n_spikes)
        self.total_steps = 0
        self.total_updates = 0
        self.last_loss = 0.0
        self.last_spike_raster = torch.empty((0, moe_cortex.n_columns))
        self.last_raw_spike_norm = 0.0
        self.last_feature_norm = 0.0
        self.last_spike_nonzero = False
        self.last_zonal_spike_count = 0
        self.last_mesh_winner_count = 0
        self.nonzero_feature_tokens = 0
        self.neural_spike_tokens = 0
        self.eventless_tokens = 0

    def set_mode(self, mode: str) -> None:
        if mode not in self.MODES:
            raise ValueError(f"Unknown cortical ablation mode: {mode}")
        self.mode = mode

    def _validate_axis(self, axis):
        if (not torch.is_tensor(axis) or axis.shape != (self.d_features,)
                or axis.dtype != torch.float32 or not torch.isfinite(axis).all()
                or not torch.isclose(axis.norm(), axis.new_tensor(1.0))):
            raise ValueError("Invalid unit direction for the local decoder")

    def set_decoder_axis(self, axis: torch.Tensor) -> None:
        """Bind one frozen, training-only population direction to this decoder."""
        self._validate_axis(axis)
        if getattr(self, "decoder_axis", None) is not None:
            raise ValueError("A calibrated decoder cannot be implicitly rebased")
        _PREDICTIONS.pop(self, None)
        self.decoder_axis = axis.detach().clone()

    def decoder_input(self, vector):
        """P = I - uuᵀ. Use the same symmetric operator for the transpose credit.

        Keep the physiological observation intact for recurrent history. An
        absent event stays zero. Old snapshots have no axis and use identity.
        """
        axis = getattr(self, "decoder_axis", None)
        if axis is None:
            return vector
        u = axis.to(vector)
        return vector - (vector @ u).unsqueeze(-1) * u

    def ensure_tokens(self, token_ids: Sequence[int]) -> None:
        if not self.learning_enabled:
            return
        new = [int(t) for t in dict.fromkeys(token_ids) if int(t) not in self.token_to_col]
        if not new:
            return
        start = len(self.token_ids)
        for i, tid in enumerate(new, start):
            self.token_to_col[tid] = i
            self.token_ids.append(tid)
        init = torch.randn(self.d_features, len(new), generator=self.generator) * 0.001
        self.w_projector = torch.cat((self.w_projector, init.to(self.w_projector.device)), dim=1)

    @staticmethod
    def _final_zonal_source_mask(frame) -> Optional[torch.Tensor]:
        """Return cells whose *final* mesh source is a cortical zone.

        ``mesh_winner_zones`` records the best zonal proposal before it is
        compared with recurrent activity.  A proposal alone is not evidence
        that the decoder received a zonal pattern: recurrence may win every
        cell.  Older frames without ``mesh_final_source`` retain the legacy
        winner mask as a compatibility fallback.
        """
        final_source = getattr(frame, "mesh_final_source", None)
        if isinstance(final_source, torch.Tensor):
            return final_source >= 0
        winners = getattr(frame, "mesh_winner_zones", None)
        if isinstance(winners, torch.Tensor):
            return winners >= 0
        return None

    def cortical_features(self, cortical_out, mode: Optional[str] = None) -> torch.Tensor:
        mode = self.mode if mode is None else mode
        if mode not in self.MODES:
            raise ValueError(f"Unknown cortical ablation mode: {mode}")
        event_frames = tuple(getattr(cortical_out, "zone_event_frames", ()))
        frame_inputs = [frame for frame in event_frames
                        if getattr(frame, "mesh_activity", None) is not None]
        if frame_inputs:
            tick_ids = [int(getattr(frame, "tick_id", index))
                        for index, frame in enumerate(frame_inputs)]
            if any(right <= left for left, right in zip(tick_ids, tick_ids[1:])):
                raise ValueError("MeshVectorFrame tick IDs must increase within a dwell")
            mesh_patterns = [frame.mesh_activity for frame in frame_inputs]
        else:
            mesh_activity = getattr(cortical_out, "mesh_activity", None)
            if mesh_activity is None:
                raise ValueError("The temporal decoder requires a mesh population pattern")
            mesh_patterns = [mesh_activity]
            tick_ids = [int(getattr(cortical_out, "tick_id", 0))]
        mesh_population_ticks = torch.stack([
            pattern.detach().float().mean(dim=0).reshape(-1)
            for pattern in mesh_patterns
        ], dim=0)
        if mesh_population_ticks.shape[1] != self.mesh_population_size:
            raise ValueError("Mesh population width changed; create a new decoder for the new architecture")
        if self.collect_telemetry:
            self.last_raw_spike_norm = float(mesh_population_ticks.norm().item())
        else:
            self.last_raw_spike_norm = 0.0
        # A nonzero recurrent membrane pattern is not, by itself, a zonal
        # event. Gate on the final source after zonal/recurrent competition,
        # not on the raw zonal proposal; otherwise a tiny recurrent residue
        # can be normalized into a unit-length token feature.
        zonal_spike_count = 0
        mesh_winner_count = 0
        winner_observed = False
        has_any_mesh_winner = False
        has_zonal_event = False
        has_mesh_winner_by_tick = []
        for frame in frame_inputs:
            zonal = getattr(frame, "spikes_by_zone", None)
            if self.collect_telemetry and isinstance(zonal, torch.Tensor):
                zonal_spike_count += int(torch.count_nonzero(zonal).item())
            zonal_source_mask = self._final_zonal_source_mask(frame)
            if isinstance(zonal_source_mask, torch.Tensor):
                winner_observed = True
                has_winner = bool(zonal_source_mask.any().item())
                has_any_mesh_winner = has_any_mesh_winner or has_winner
                if self.collect_telemetry:
                    mesh_winner_count += int(zonal_source_mask.sum().item())
                has_mesh_winner_by_tick.append(has_winner)
            else:
                if isinstance(zonal, torch.Tensor):
                    has_zonal_event = has_zonal_event or bool(zonal.any().item())
                has_mesh_winner_by_tick.append(None)
        if not frame_inputs:
            self.last_spike_nonzero = False
            # Compatibility for callers that supply a legacy cortical result
            # without event frames: the raster is the direct source-spike
            # record. `combined_spikes` is intentionally not used here; it
            # can contain continuous recurrent mesh activity.
            raster = getattr(cortical_out, "spike_count_window", None)
            if isinstance(raster, torch.Tensor):
                has_zonal_event = bool(raster.any().item())
                self.last_spike_nonzero = has_zonal_event
                if self.collect_telemetry:
                    zonal_spike_count = int(torch.count_nonzero(raster).item())
        self.last_zonal_spike_count = zonal_spike_count
        self.last_mesh_winner_count = mesh_winner_count
        if winner_observed:
            self.last_spike_nonzero = has_any_mesh_winner
            for tick_index, has_winner in enumerate(has_mesh_winner_by_tick):
                if has_winner is False:
                    mesh_population_ticks[tick_index].zero_()
        else:
            # Older result objects have no mesh winner trace. Use actual
            # source spikes as the conservative event indicator.
            self.last_spike_nonzero = has_zonal_event
            if not self.last_spike_nonzero:
                mesh_population_ticks.zero_()
        self.last_mesh_population_ticks = mesh_population_ticks.detach().clone()
        self.mesh_vector_encoder = self.mesh_vector_encoder.to(mesh_population_ticks)
        mesh_population_bins = F.adaptive_avg_pool1d(
            mesh_population_ticks.transpose(0, 1).unsqueeze(0), self.temporal_bins
        ).squeeze(0).transpose(0, 1).contiguous()
        if (getattr(self, "pool_before_projection", False) and not self.learning_enabled
                and len(tick_ids) > self.temporal_bins):
            mesh_vector_bins = mesh_population_bins @ self.mesh_vector_encoder
        else:
            mesh_vector_frames = tuple(
                MeshVectorFrame(tick_id=tick_id, vector=mesh_population_ticks[index]
                                @ self.mesh_vector_encoder)
                for index, tick_id in enumerate(tick_ids)
            )
            mesh_vectors = torch.stack([frame.vector for frame in mesh_vector_frames], dim=0)
            mesh_vector_bins = F.adaptive_avg_pool1d(
                mesh_vectors.transpose(0, 1).unsqueeze(0), self.temporal_bins
            ).squeeze(0).transpose(0, 1).contiguous()
        if mesh_vector_bins.shape[1] != self.mesh_vector_dim:
            raise ValueError("MeshVectorFrame width changed; expected 256D")
        self.last_mesh_vector_bins = mesh_vector_bins.detach().clone()
        self.last_mesh_population_bins = mesh_population_bins.detach().clone()
        self.last_mesh_vector_tick_ids = tuple(tick_ids)
        self.temporal_encoder = self.temporal_encoder.to(mesh_vector_bins)
        latent = mesh_vector_bins @ self.temporal_encoder
        pattern_direction = latent.reshape(-1)
        # F.normalize maps the zero vector to zero, so a separate scalar norm
        # readback is unnecessary. Eventless frames were zeroed above.
        pattern_direction = F.normalize(pattern_direction, dim=0)
        # Preserve a compact per-bin population-rate signal beside the
        # normalized pattern direction. Unlike the direction block, this
        # block intentionally retains amplitude for NE/other gain effects.
        rate_profile = mesh_population_bins.abs().mean(dim=1) * self.rate_feature_scale
        features = torch.cat((pattern_direction, rate_profile))
        if features.numel() + self.event_extension_dim != self.d_features:
            raise ValueError("MoE cortical output dimensions changed")
        if mode == "disabled":
            features = torch.zeros_like(features)
        elif mode == "constant":
            features = self.constant_features.to(features)
        elif mode == "shuffled":
            features = features.index_select(0, self.shuffle_indices.to(features.device))
        if self.collect_telemetry:
            self.last_feature_norm = float(features.norm().item())
        else:
            self.last_feature_norm = 0.0
        return features

    def predict(self, cortical_out, token_ids: Sequence[int], mode: Optional[str] = None) -> torch.Tensor:
        _PREDICTIONS.pop(self, None)
        prior = (self.last_features[64:128].detach().clone()
                 if self.requires_prediction_credit else None)
        features = self.cortical_features(cortical_out, mode)
        self.last_features = features.clone()
        if self.collect_telemetry:
            self.nonzero_feature_tokens = int(getattr(self, "nonzero_feature_tokens", 0)) + int(
                self.last_feature_norm > 0.0)
            self.neural_spike_tokens = int(getattr(self, "neural_spike_tokens", 0)) + int(
                self.last_spike_nonzero)
            self.eventless_tokens = int(getattr(self, "eventless_tokens", 0)) + int(
                not self.last_spike_nonzero)
        read = self.decoder_input(features)
        # A gather over the complete ordered vocabulary copies the entire
        # projector for each token. Keep the sparse/reordered contract below.
        if self.token_ids and (token_ids is self.token_ids or
                               (isinstance(token_ids, (list, tuple))
                                and list(token_ids) == self.token_ids)):
            scores = (read.to(self.w_projector) @ self.w_projector).to(features)
            if (self.learning_enabled and (mode or self.mode) == "normal"
                    and not torch.is_inference_mode_enabled()):
                cortical_out._scored_for_credit = True
                _PREDICTIONS[self] = (cortical_out, prior, scores,
                                      _credit_stamp(self, cortical_out, scores))
            return scores
        scores = torch.zeros(len(token_ids), device=features.device)
        known = [(i, self.token_to_col[int(t)]) for i, t in enumerate(token_ids) if int(t) in self.token_to_col]
        if known:
            positions, cols = zip(*known)
            scores[list(positions)] = (read.to(self.w_projector)
                                       @ self.w_projector[:, list(cols)]).to(features)
        return scores

    @staticmethod
    def _temporal_bin_credit_to_ticks(credit_bins: torch.Tensor, n_ticks: int) -> torch.Tensor:
        """Map decoder-bin credit back over the exact adaptive-pooling intervals.

        This is the local transpose of the time pooling used by
        ``cortical_features``. Overlapping bins (when dwell ticks < bins) each
        contribute their averaged credit to the tick(s) that formed them.
        """
        credit = credit_bins.detach().float()
        if credit.ndim != 2 or credit.shape[0] < 1 or int(n_ticks) < 1:
            raise ValueError("Temporal credit needs [bins, population] and at least one mesh tick")
        n_bins = int(credit.shape[0])
        tick_credit = torch.zeros(int(n_ticks), credit.shape[1], device=credit.device,
                                  dtype=credit.dtype)
        for bin_index in range(n_bins):
            start = (bin_index * int(n_ticks)) // n_bins
            end = ((bin_index + 1) * int(n_ticks) + n_bins - 1) // n_bins
            end = max(start + 1, min(int(n_ticks), end))
            tick_credit[start:end].add_(credit[bin_index] / float(end - start))
        return tick_credit

    def learn(self, cortical_out, target_token: int, token_ids: Optional[Sequence[int]] = None,
              task_modulation: float = 1.0,
              modulators: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        self.validate_online_learning()
        receipt = _PREDICTIONS.get(self)
        if getattr(cortical_out, "_credit_used", False):
            raise ValueError("Forward already consumed")
        if receipt is not None and receipt[0] is cortical_out:
            _, previous, scores, stamp = receipt
            if (target_token not in self.token_to_col or
                    (token_ids is not None and token_ids is not self.token_ids and
                     list(token_ids) != self.token_ids) or
                    stamp != _credit_stamp(self, cortical_out, scores) or
                    not torch.isfinite(scores).all()):
                raise ValueError("Changed weights, event, scores or vocabulary after prediction")
            if self.requires_prediction_credit:
                ticks = tuple(f.tick_id for f in cortical_out.zone_event_frames)
                if (not ticks or ticks != self.last_mesh_vector_tick_ids or
                        previous.shape != (64,) or not torch.isfinite(previous).all()):
                    raise ValueError("Invalid coincidence history or event clock")
            _PREDICTIONS.pop(self)
            cortical_out._credit_used = True
            kwargs = ({"coincidence": (previous, scores.detach())} if previous is not None
                      else {"predicted": scores.detach()})
            return self._learn_token(cortical_out, target_token, self.token_ids,
                                     task_modulation, modulators, **kwargs)
        if self.requires_prediction_credit:
            raise RuntimeError("Need this loop's latest full prediction or a frozen LocalProjector")
        if getattr(cortical_out, "_scored_for_credit", False):
            raise ValueError("Stale population prediction")
        # Standalone population lessons can still start from an unscored
        # cortical observation (including vocabulary growth).
        return self._learn_token(cortical_out, target_token, token_ids, task_modulation, modulators)

    def _learn_token(self, cortical_out, target_token, token_ids, task_modulation,
                     modulators, *, coincidence=None, predicted=None):
        if not self.learning_enabled or self.mode != "normal" or task_modulation <= 0.0:
            return {"loss": None, "loss_status": "not_updated",
                    "apical_error_norm": 0.0,
                    "feature_norm": float(self.last_features.detach().float().norm()),
                    "pattern_direction_norm": float(
                        self.last_features[:self.pattern_feature_dim].detach().float().norm()),
                    "temporal_rate_profile_norm": float(
                        self.last_features[self.pattern_feature_dim:self.pattern_feature_dim+self.rate_feature_dim].detach().float().norm()),
                    "mesh_vector_encoder_update_norm": 0.0,
                    "mesh_recurrent_nmda_gain_mean": None,
                    "mesh_recurrent_nmda_gain_ticks": 0,
                    "readout_update_norm": 0.0, "updated": False,
                    "skip_reason": "learning_disabled_or_gated"}
        # IntegratedOrganism captures both eligibility tensors only on plastic
        # ticks. Never apply the end-of-dwell trace to a nonplastic tick.
        event_frames = tuple(getattr(cortical_out, "zone_event_frames", ()))
        clocked = (getattr(self.moe_cortex, "integrated_clock_enabled", False)
                   or any(frame.chemistry is not None for frame in event_frames))
        if clocked and not event_frames:
            raise ValueError("Missing tick frames from the integrated cortical clock")
        plasticity_samples = []
        credit_indices = []
        zonal_traces = []
        recurrent_traces = []
        for i, frame in enumerate(event_frames):
            chemistry = frame.chemistry
            if clocked and chemistry is None:
                raise ValueError("Missing chemistry on a clocked mesh frame")
            sample = chemistry.plasticity_at(frame.tick_id) if clocked else None
            if frame.mesh_activity is None or (i and frame.tick_id <= event_frames[i - 1].tick_id):
                raise ValueError("Mesh credit requires ordered tick IDs and one population per frame")
            zonal = frame.mesh_zonal_eligibility
            recurrent = frame.mesh_recurrent_eligibility
            if zonal is None and recurrent is None:
                continue
            if not isinstance(zonal, torch.Tensor) or not isinstance(recurrent, torch.Tensor):
                raise ValueError("Expected paired zonal and recurrent eligibility tensors")
            credit_indices.append(i)
            zonal_traces.append(zonal)
            recurrent_traces.append(recurrent)
            if sample is not None:
                plasticity_samples.append(sample)
        if token_ids is not self.token_ids or int(target_token) not in self.token_to_col:
            candidate_ids = list(token_ids) if token_ids is not None else []
            self.ensure_tokens(candidate_ids + [int(target_token)])
        features = (self.cortical_features(cortical_out) if coincidence is None and predicted is None
                    else self.last_features)
        if not self.last_spike_nonzero:
            # A local token association cannot be learned from an eventless
            # mesh tick. Do not count a zero-gradient readout call as an
            # update, and do not send its fabricated credit into the mesh.
            return {
                "loss": None,
                "loss_status": "eventless",
                "feature_norm": float(features.detach().float().norm()),
                "raw_spike_feature_norm": self.last_raw_spike_norm,
                "spike_feature_nonzero": False,
                "zonal_spike_count": int(self.last_zonal_spike_count),
                "mesh_winner_count": int(self.last_mesh_winner_count),
                "updated": False,
                "skip_reason": "no_mesh_winner_event",
            }
        with torch.no_grad():
            # This decoder learns from the mesh population pattern alone.
            # Readout, PC and memory evidence are not injected as auxiliary
            # token logits into its local learning signal.
            weights = self.w_projector
            read = self.decoder_input(features)
            logits = (coincidence[1] if coincidence is not None else
                      predicted if predicted is not None else (read.to(weights) @ weights).to(features))
            target_position = self.token_to_col[int(target_token)]
            error = -torch.softmax(logits, dim=0)
            error[target_position] += 1.0
            self.last_loss = float(-torch.log_softmax(logits, dim=0)[target_position])
            # Local transpose credit assignment at the token synapse; no global BPTT.
            device_error = error.to(weights)
            credit = self.decoder_input((weights @ device_error).to(features))
            if coincidence is None:
                pattern_credit = credit[:self.pattern_feature_dim]
                rate_credit = credit[self.pattern_feature_dim:]
                latent_credit = pattern_credit.reshape(self.temporal_bins, self.latent_populations)
            else:
                from ziwago.cognition.language.scalable_events import local_credit
                latent_credit, rate_credit, direct, binding = local_credit(
                    self, event_frames, coincidence[0], cortical_out.language_onset, credit)
            vector_bins = self.last_mesh_vector_bins.to(features)
            population_bins = self.last_mesh_population_bins.to(features)
            population_ticks = self.last_mesh_population_ticks.to(features)
            vector_bin_credit = latent_credit @ self.temporal_encoder.to(features).transpose(0, 1)
            vector_tick_credit = self._temporal_bin_credit_to_ticks(
                vector_bin_credit, len(population_ticks))
            mesh_vector_encoder = self.mesh_vector_encoder.to(features)
            pattern_population_credit_by_tick = (
                vector_tick_credit @ mesh_vector_encoder.transpose(0, 1))
            # Local transpose of mean(abs(population activity)) for each time
            # bin; it rejoins pattern credit at the corresponding mesh ticks.
            rate_population_credit_by_bin = (
                rate_credit.unsqueeze(1)
                * population_bins.sign()
                * (self.rate_feature_scale / float(self.mesh_population_size))
            )
            rate_population_credit_by_tick = self._temporal_bin_credit_to_ticks(
                rate_population_credit_by_bin, len(population_ticks))
            population_credit_by_tick = (
                pattern_population_credit_by_tick + rate_population_credit_by_tick)
            if coincidence is not None:
                population_credit_by_tick.add_(direct)
            # The forward decoder zeros eventless mesh frames before forming
            # token features. Apply the same gate to local temporal credit so
            # a retained eligibility trace cannot teach a frame the decoder
            # never observed.
            forward_event_mask = []
            for frame in event_frames:
                zonal_source_mask = self._final_zonal_source_mask(frame)
                if isinstance(zonal_source_mask, torch.Tensor):
                    forward_event_mask.append(bool(zonal_source_mask.any().item()))
                else:
                    forward_event_mask.append(None)
            if (len(forward_event_mask) == population_credit_by_tick.shape[0]
                    and all(value is not None for value in forward_event_mask)):
                mask = torch.tensor(forward_event_mask, device=population_credit_by_tick.device,
                                    dtype=population_credit_by_tick.dtype)
                population_credit_by_tick = population_credit_by_tick * mask.unsqueeze(-1)
            apical = population_credit_by_tick.mean(dim=0).clone()
            apical = apical.clamp(-1.5, 1.5)
            mod = min(2.5, max(0.0, float(task_modulation)))
            # Нейрохимия доходит до синапса СВОИМИ каналами, а не одним
            # скаляром: ацетилхолин (мускариновый гейт колонки) и фазовая
            # дофаминовая передача (D1/D2-гейт) идут в апикальную инъекцию
            # ошибки, где для них уже есть места в интерфейсе колонки.
            ach = float((modulators or {}).get("ach", 0.5))
            da_phasic = (modulators or {}).get("da_phasic")
            apical_error_norm_by_zone = {}
            for cid in cortical_out.active_expert_ids:
                col = self.moe_cortex.columns[cid]
                gate = float(cortical_out.gating_weights[cid])
                project_credit = getattr(
                    self.moe_cortex.synaptic_mesh,
                    "project_population_credit_to_zone", None)
                if not callable(project_credit):
                    raise RuntimeError(
                        "Cortical Synaptic Mesh must provide zone-addressed "
                        "population credit projection")
                local_apical = project_credit(apical, cid)
                if (not isinstance(local_apical, torch.Tensor)
                        or local_apical.shape[-1] != col.pyr.v_a.shape[-1]):
                    raise ValueError(
                        f"Zone {cid} projected credit must match the column width "
                        f"({col.pyr.v_a.shape[-1]})")
                gated_local_apical = local_apical * gate
                eff = col.inject_apical_error(gated_local_apical, f_mod=mod,
                                              ach=ach, da_phasic=da_phasic)
                apical_error_norm_by_zone[str(cid)] = float(
                    gated_local_apical.detach().float().norm())
                # The apical gate is a distinct receiver. Do not replay the
                # same token credit through basal alpha/w_syn a second time.
                col.dendrite.learn_apical_gate(eff, f_mod=mod * gate)
            encoder_update = vector_bins.transpose(0, 1) @ latent_credit
            encoder_update = encoder_update / float(self.temporal_bins)
            temporal_encoder_before = self.temporal_encoder.clone()
            self.temporal_encoder.add_(encoder_update.to(self.temporal_encoder),
                                      alpha=self.learning_rate * 0.1 * mod).clamp_(-2.0, 2.0)
            temporal_encoder_applied_delta_norm = float(
                (self.temporal_encoder - temporal_encoder_before).norm())
            mesh_vector_encoder_update = population_ticks.transpose(0, 1) @ vector_tick_credit
            if coincidence is not None:
                mesh_vector_encoder_update.add_(binding)
            mesh_vector_encoder_update = mesh_vector_encoder_update / float(self.temporal_bins)
            mesh_vector_encoder_before = self.mesh_vector_encoder.clone()
            self.mesh_vector_encoder.add_(
                mesh_vector_encoder_update.to(self.mesh_vector_encoder),
                alpha=self.learning_rate * 0.1 * mod).clamp_(-2.0, 2.0)
            mesh_vector_encoder_applied_delta_norm = float(
                (self.mesh_vector_encoder - mesh_vector_encoder_before).norm())
            dopamine = float((modulators or {}).get(
                "da_phasic", (modulators or {}).get("da", 0.5)))
            if credit_indices:
                eligible_credit = (population_credit_by_tick if len(credit_indices) == len(event_frames)
                                   else population_credit_by_tick[credit_indices])
                mesh_update_norm = self.moe_cortex.synaptic_mesh.learn(
                    eligible_credit, dopamine=dopamine,
                    eligibility_by_tick=zonal_traces,
                    recurrent_eligibility_by_tick=recurrent_traces,
                    plasticity_by_tick=plasticity_samples or None,
                    temporal_credit_denominator=self.temporal_bins,
                    task_modulation=mod)
            elif clocked:
                mesh_update_norm = 0.0
            else:
                # Standalone cortex callers have no physiology clock.
                mesh_update_norm = self.moe_cortex.synaptic_mesh.learn(
                    population_credit_by_tick.mean(dim=0), dopamine=dopamine,
                    task_modulation=mod)
            opt = getattr(self, "projector_optimizer", "sgd")
            rms_state = getattr(self, "_projector_rms_state", None)
            if opt == "rmsprop" and (rms_state is None or rms_state.shape != (self.w_projector.size(1),)):
                rms_state = torch.zeros(self.w_projector.size(1), dtype=torch.float32,
                                        device=self.w_projector.device)
                self._projector_rms_state = rms_state
            readout_update_norm, readout_applied_delta_norm = _update_projector(
                self.w_projector, read, device_error, self.learning_rate * mod,
                optimizer=opt,
                weight_decay=float(getattr(self, "projector_weight_decay", 0.0)),
                rms_state=rms_state,
                rms_decay=float(getattr(self, "projector_rms_decay", 0.99)),
                rms_eps=float(getattr(self, "projector_rms_eps", 1e-4)))
            self.last_features = features.clone()
            self.last_token_error = error.clone()
            self.last_apical_error = apical.clone()
            self.total_updates += 1
        return {"loss": self.last_loss, "loss_status": "scored",
                "predicted_before_update": int(self.token_ids[int(logits.argmax())]),
                "apical_error_norm": float(apical.norm()),
                "feature_norm": float(features.detach().float().norm()),
                "pattern_direction_norm": float(
                    features[:self.pattern_feature_dim].detach().float().norm()),
                "temporal_rate_profile_norm": float(
                    features[self.pattern_feature_dim:].detach().float().norm()),
                "raw_spike_feature_norm": self.last_raw_spike_norm,
                "spike_feature_nonzero": self.last_spike_nonzero,
                "temporal_encoder_update_norm": float(encoder_update.norm()),
                "temporal_encoder_applied_delta_norm": temporal_encoder_applied_delta_norm,
                "mesh_vector_encoder_update_norm": float(mesh_vector_encoder_update.norm()),
                "mesh_vector_encoder_applied_delta_norm": mesh_vector_encoder_applied_delta_norm,
                "mesh_update_norm": float(mesh_update_norm),
                "mesh_recurrent_nmda_gain_mean": (
                    sum(s.nmda_gain for s in plasticity_samples) / len(plasticity_samples)
                    if plasticity_samples else None),
                "mesh_recurrent_nmda_gain_ticks": len(plasticity_samples),
                "mesh_da_phasic_sum": sum(s.da_phasic for s in plasticity_samples),
                "mesh_da_phasic_ticks": len(plasticity_samples),
                "mesh_credit_time_resolved": bool(credit_indices),
                "mesh_credit_event_ticks": len(credit_indices),
                "apical_error_norm_by_zone": apical_error_norm_by_zone,
                "readout_update_norm": readout_update_norm,
                "readout_applied_delta_norm": readout_applied_delta_norm,
                "mesh_winner_count": int(self.last_mesh_winner_count),
                "updated": True}

    def step(self, x_in: torch.Tensor, token_ids: Sequence[int], target_token: Optional[int] = None,
             learn: bool = False, task_modulation: float = 1.0, mode: Optional[str] = None,
             cortical_step=None):
        do_learn = bool(learn and self.learning_enabled and self.mode == "normal"
                        and (mode is None or mode == "normal"))
        if do_learn and target_token is not None and self.requires_prediction_credit:
            self.validate_online_learning()
            # A coincidence forward commits its history. Its target cannot be
            # retrofitted into the distribution after advancing the cortex.
            ids = list(token_ids)
            if (target_token not in ids or ids[:len(self.token_ids)] != self.token_ids
                    or len(ids) != len(set(ids))):
                raise ValueError("Online coincidence needs the full ordered decoder vocabulary")
            self.ensure_tokens(ids)
        # Unsupervised MoE plasticity is not a substitute for the task-specific apical error.
        cortical_out = (self.moe_cortex.step(x_in=x_in, learn=False, f_mod=task_modulation)
                        if cortical_step is None else cortical_step(x_in))
        scores = self.predict(cortical_out, token_ids, mode)
        counts = getattr(cortical_out, "spike_count_window", None)
        if counts is None:
            active = set(cortical_out.active_expert_ids)
            count_device = getattr(
                getattr(cortical_out, "combined_spikes", None), "device",
                self.moe_cortex.w_router.device)
            counts = torch.tensor([[float(self.moe_cortex._last_col_spikes[i].sum()) if i in active else 0.0
                                    for i in range(self.moe_cortex.n_columns)]],
                                  device=count_device)
        self.last_spike_raster = torch.cat((self.last_spike_raster, counts.to(self.last_spike_raster)), dim=0)[-512:]
        self.total_steps += 1
        if do_learn and target_token is not None:
            self.learn(cortical_out, target_token, token_ids, task_modulation)
        return scores, cortical_out

    def export_dynamic_state_dict(self) -> Dict[str, object]:
        self._ensure_activity_telemetry()
        return export_runtime_paths(self, [(name,) for name in (
            "generator", "last_features", "last_token_error", "last_apical_error",
            "last_mesh_population_ticks", "last_mesh_population_bins",
            "last_mesh_vector_bins", "last_mesh_vector_tick_ids",
            "total_steps", "total_updates", "last_loss", "last_spike_raster",
            "last_raw_spike_norm", "last_feature_norm",
            "last_spike_nonzero", "last_zonal_spike_count",
            "last_mesh_winner_count", "nonzero_feature_tokens",
            "neural_spike_tokens", "eventless_tokens",
        )])

    def feature_component_telemetry(self) -> Dict[str, object]:
        features = getattr(self, "last_features", torch.zeros(self.d_features)).detach().float()
        pattern_direction = features[:self.pattern_feature_dim]
        rate_profile = features[self.pattern_feature_dim:self.pattern_feature_dim+self.rate_feature_dim]
        return {
            "pattern_direction_norm": float(pattern_direction.norm()),
            "temporal_rate_profile_norm": float(rate_profile.norm()),
            "temporal_rate_profile": [float(value) for value in rate_profile],
            "mesh_vector_dim": int(self.mesh_vector_dim),
            "mesh_vector_tick_count": len(getattr(self, "last_mesh_vector_tick_ids", ())),
            "mesh_vector_tick_ids": list(getattr(self, "last_mesh_vector_tick_ids", ())),
            "mesh_vector_bins_norm": float(
                getattr(self, "last_mesh_vector_bins", torch.empty(0)).detach().float().norm()),
        }

    def activity_telemetry(self) -> Dict[str, object]:
        self._ensure_activity_telemetry()
        raster = getattr(self, "last_spike_raster", torch.empty((0, 0)))
        rows = int(raster.shape[0]) if raster.ndim == 2 else 0
        active_rows = int((raster.sum(dim=1) > 0).sum().item()) if rows else 0
        feature_components = self.feature_component_telemetry()
        return {
            "tokens_observed": int(getattr(self, "total_steps", 0)),
            "tokens_with_spikes": int(getattr(self, "neural_spike_tokens", 0)),
            "last_zonal_spike_count": int(getattr(self, "last_zonal_spike_count", 0)),
            "last_mesh_winner_count": int(getattr(self, "last_mesh_winner_count", 0)),
            "eventless_tokens": int(getattr(self, "eventless_tokens", 0)),
            "tokens_with_nonzero_decoder_features": int(
                getattr(self, "nonzero_feature_tokens", 0)),
            "recent_raster_tokens": rows,
            "recent_raster_active_fraction": active_rows / max(1, rows),
            "last_raw_spike_norm": float(getattr(self, "last_raw_spike_norm", 0.0)),
            "last_projector_feature_norm": float(getattr(self, "last_feature_norm", 0.0)),
            "last_pattern_direction_norm": feature_components["pattern_direction_norm"],
            "last_temporal_rate_profile_norm": feature_components[
                "temporal_rate_profile_norm"],
            "last_temporal_rate_profile": feature_components["temporal_rate_profile"],
        }

    def _ensure_activity_telemetry(self) -> bool:
        defaults = {
            "last_raw_spike_norm": 0.0,
            "last_feature_norm": 0.0, "last_spike_nonzero": False,
            "last_zonal_spike_count": 0, "last_mesh_winner_count": 0,
            "nonzero_feature_tokens": 0,
            "neural_spike_tokens": 0,
            "eventless_tokens": 0,
        }
        missing = [name for name in defaults if not hasattr(self, name)]
        for name in missing:
            setattr(self, name, defaults[name])
        return bool(missing)

    def load_dynamic_state_dict(self, state: Dict[str, object]) -> None:
        _PREDICTIONS.pop(self, None)
        load_runtime_paths(self, state, reuse_current_tensors=True)

    def export_state_dict(self, reuse_tensors: bool = False,
                          versions: Optional[Dict[int, Tuple[torch.Tensor, int]]] = None
                          ) -> Dict[str, object]:
        """ЛёГКИЙ режим: крупные тензоры не клонируются (read-only оценка)."""
        return export_runtime_tree({k: v for k, v in vars(self).items() if k != "moe_cortex"},
                                   reuse_tensors=reuse_tensors, _versions=versions)

    def validate_state_dict(self, state: Dict[str, object]) -> None:
        # Reject old layout before touching any live weights/state. This is a
        # new architecture boundary, not a silent checkpoint migration.
        if not isinstance(state, dict):
            raise ValueError("Checkpoint is missing the mesh-temporal language state")
        if state.get("architecture_id") != self.architecture_id:
            raise ValueError(
                "Checkpoint belongs to a different language architecture; "
                f"start a fresh run for {self.architecture_id}."
            )
        if ("pool_before_projection" in state
                and not isinstance(state["pool_before_projection"], bool)):
            raise ValueError("pool_before_projection checkpoint setting must be bool")
        projector = state.get("w_projector")
        if "decoder_axis" in state:
            self._validate_axis(state["decoder_axis"])
        mesh_vector_encoder = state.get("mesh_vector_encoder")
        encoder = state.get("temporal_encoder")
        if (not isinstance(projector, torch.Tensor) or projector.ndim != 2
                or projector.shape[0] != self.d_features):
            raise ValueError("Mesh-temporal checkpoint has an incompatible decoder projector")
        token_ids = state.get("token_ids")
        token_to_col = state.get("token_to_col")
        if (not isinstance(token_ids, list)
                or any(not isinstance(token_id, int) or isinstance(token_id, bool)
                       or token_id < 0 for token_id in token_ids)):
            raise ValueError("Mesh-temporal checkpoint has invalid or duplicate token IDs")
        if (not isinstance(token_to_col, dict)
                or any(not isinstance(token_id, int) or isinstance(token_id, bool)
                       for token_id in token_to_col)
                or any(not isinstance(column, int) or isinstance(column, bool)
                       for column in token_to_col.values())):
            raise ValueError("Mesh-temporal checkpoint has an invalid token-to-column map")
        # Injectivity follows from checking both lengths and every inverse
        # mapping. A duplicate cannot map to two different column indices.
        if (len(token_to_col) != len(token_ids)
                or any(token_to_col.get(token_id) != column
                       for column, token_id in enumerate(token_ids))):
            raise ValueError("Mesh-temporal checkpoint vocabulary maps are not a bijection (invalid or duplicate token IDs)")
        if int(projector.shape[1]) != len(token_ids):
            raise ValueError("Mesh-temporal checkpoint vocabulary does not match decoder width")
        if (not isinstance(mesh_vector_encoder, torch.Tensor)
                or tuple(mesh_vector_encoder.shape) !=
                (self.mesh_population_size, self.mesh_vector_dim)):
            raise ValueError("Mesh-temporal checkpoint has an incompatible 256D mesh-vector encoder")
        if (not isinstance(encoder, torch.Tensor)
                or tuple(encoder.shape) != (self.mesh_vector_dim, self.latent_populations)):
            raise ValueError("Mesh-temporal checkpoint has an incompatible temporal encoder")
        expected_dimensions = {
            "mesh_population_size": self.mesh_population_size,
            "mesh_vector_dim": self.mesh_vector_dim,
            "temporal_bins": self.temporal_bins,
            "latent_populations": self.latent_populations,
            "pattern_feature_dim": self.pattern_feature_dim,
            "rate_feature_dim": self.rate_feature_dim,
            "d_features": self.d_features,
        }
        for name, expected in expected_dimensions.items():
            value = state.get(name)
            if (not isinstance(value, int) or isinstance(value, bool)
                    or value != expected):
                raise ValueError(
                    f"Mesh-temporal checkpoint has incompatible {name}: "
                    f"expected {expected}, got {value!r}")
        for name, tensor in (("w_projector", projector),
                             ("mesh_vector_encoder", mesh_vector_encoder),
                             ("temporal_encoder", encoder)):
            if not all(bool(torch.isfinite(part).all()) for part in tensor.split(16)):
                raise ValueError(f"Mesh-temporal checkpoint contains non-finite {name}")

    def load_state_dict(self, state: Dict[str, object],
                        remove_missing_attributes: bool = False) -> None:
        _PREDICTIONS.pop(self, None)
        self.validate_state_dict(state)
        # Old checkpoints do not contain this newly introduced option. Keep the
        # constructor/config value in that case, even in strict restore mode.
        pool_before_projection = bool(getattr(self, "pool_before_projection", False))
        restored = load_runtime_tree(
            {k: v for k, v in vars(self).items() if k != "moe_cortex"},
            state,
            # Как и в moe_cortex: восстановление идёт в живые тензоры, иначе
            # лёгкий снимок клонировался бы целиком при откате.
            _reuse_current_tensors=True,
            _remove_missing_attributes=remove_missing_attributes,
        )
        for key in list(vars(self)):
            if key != "moe_cortex" and key not in restored and not callable(getattr(self, key)):
                delattr(self, key)
        for key, val in restored.items():
            setattr(self, key, val)
        if "pool_before_projection" not in state:
            self.pool_before_projection = pool_before_projection
        # A restore over a calibrated owner must never contaminate an old
        # checkpoint. The default non-strict loader retains missing fields.
        if "decoder_axis" not in state:
            vars(self).pop("decoder_axis", None)

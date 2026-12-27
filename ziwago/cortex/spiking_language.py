"""Temporal population decoder for the recurrent cortical synaptic mesh."""
from __future__ import annotations

import math
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .moe_cortex import (export_runtime_paths, export_runtime_tree, load_runtime_paths,
                         load_runtime_tree)


# Transient, single-use forward ownership. Not part of runtime exports or
# checkpoints. At most one outstanding teacher step per live decoder.
_PREDICTIONS = weakref.WeakKeyDictionary()
_NO_PREDICTION_CREDIT = ContextVar("ziwago_no_prediction_credit", default=())
_ACTIVE_PREDICTED_SCALE: ContextVar[Optional[float]] = ContextVar("ziwago_active_predicted_scale", default=None)


def require_quiescent_prediction_credit(loop, operation):
    """A pending teaching receipt is not serialized: do not invalidate it by restore."""
    if loop in _PREDICTIONS:
        raise RuntimeError(f"Consume outstanding SLL prediction credit before {operation}")


@contextmanager
def without_prediction_credit(loop):
    """Score a read-only language decision without issuing a teaching receipt.

    This is separate from changing learning_enabled, which also affects the
    numerical feature path. Training forwards keep their existing behavior.
    """
    require_quiescent_prediction_credit(loop, "read-only language scoring")
    token = _NO_PREDICTION_CREDIT.set((*_NO_PREDICTION_CREDIT.get(), loop))
    try:
        yield
    finally:
        _NO_PREDICTION_CREDIT.reset(token)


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


def _receipt_version(value):
    """Process-local structural/version stamp, not a byte-authentication hash."""
    if torch.is_tensor(value):
        return ("tensor", _stamp(value))
    if isinstance(value, (tuple, list)):
        return ("sequence", id(value), tuple(_receipt_version(item) for item in value))
    if value is None or type(value) in (str, int, float, bool):
        return (type(value).__name__, value)
    return ("object", id(value))


def _owner_credit_stamp(loop, ids, tick_id):
    columns = getattr(loop.moe_cortex, "columns", ())
    slots = []
    for cid in ids:
        if type(cid) is not int or not 0 <= cid < len(columns):
            slots.append((cid, "invalid-zone"))
            continue
        col = columns[cid]
        resolve = getattr(col, "_apical_credit_slot", None)
        resolved = resolve(tick_id) if callable(resolve) else None
        # The resolved wrapper is newly created on each lookup; stamp the
        # actual historical trace (including its tensor versions), not that
        # transient wrapper's identity.
        slots.append((cid, id(col), None if resolved is None else (
            _receipt_version(resolved[0]), resolved[1], resolved[2])))
    return tuple(slots)


def _frame_credit_stamp(loop, frame, fallback_ids):
    ids = tuple(getattr(frame, "active_zone_ids", fallback_ids) or ())
    slots = _owner_credit_stamp(loop, ids, frame.tick_id)
    chemistry = getattr(frame, "chemistry", None)
    if chemistry is None:
        chemical = None
    else:
        state = getattr(chemistry, "global_state", {})
        chemical = (
            id(chemistry), _receipt_version(getattr(chemistry, "tick_id", None)),
            _receipt_version(getattr(chemistry, "mesh_phasic_da_enabled", None)),
            _receipt_version(state.get("da_phasic")),
            _receipt_version(state.get("nmda_gain", 1.0)),
        )
    return (id(frame), frame.tick_id, ids, slots, chemical,
            tuple((name, _stamp(t)) for name in (
                "mesh_activity", "mesh_final_source", "mesh_winner_zones",
                "zone_afferents", "spikes_by_zone", "mesh_zonal_eligibility",
                "mesh_recurrent_eligibility", "zone_weights", "router_input")
                if torch.is_tensor(t := getattr(frame, name, None))))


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
    output_ids = tuple(getattr(out, "active_expert_ids", ()) or ())
    legacy = (() if frames else (
        _owner_credit_stamp(loop, output_ids, None),
        _receipt_version(getattr(out, "mesh_activity", None)),
    ))
    base_scale = float(getattr(loop, "logit_scale", 1.0))
    adaptive_scale = bool(getattr(loop, "adaptive_logit_scale_enabled", False))
    scale_stamp = (() if (base_scale == 1.0 and not adaptive_scale) else (
        base_scale,
        adaptive_scale,
        (None if not adaptive_scale or not frames else _adaptive_scale_chem_stamp(frames[-1])),
    ))
    return (tuple(_stamp(t) for t in (loop.last_features, loop.w_projector,
                                      loop.mesh_vector_encoder, loop.temporal_encoder, scores,
                                      loop.last_mesh_vector_bins, loop.last_mesh_population_bins,
                                      loop.last_mesh_population_ticks)),
            tuple(loop.token_ids), loop.mode, loop.last_spike_nonzero,
            int(loop.last_zonal_spike_count), int(loop.last_mesh_winner_count),
            tuple(loop.last_mesh_vector_tick_ids),
            code, basis, getattr(loop, "trace_control", None),
            getattr(out, "language_onset", None),
            output_ids, _receipt_version(getattr(out, "gating_weights", None)),
            tuple(_frame_credit_stamp(loop, f, output_ids) for f in frames), legacy, scale_stamp)


def _adaptive_scale_chem_stamp(frame):
    chemistry = getattr(frame, "chemistry", None)
    if chemistry is None:
        return None
    state = getattr(chemistry, "global_state", {}) or {}
    ref = getattr(chemistry, "reference_state", {}) or {}
    return (
        _receipt_version(state.get("ne")),
        _receipt_version(ref.get("ne")),
        _receipt_version(state.get("ach")),
    )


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
                 collect_telemetry: bool = False,
                 logit_scale: float = 1.0,
                 adaptive_logit_scale_enabled: bool = False,
                 router_credit_mode: str = "mean",
                 encoder_optimizer: str = "sgd"):
        if not isinstance(pool_before_projection, bool):
            raise TypeError("pool_before_projection must be a bool")
        if projector_optimizer not in ("sgd", "rmsprop"):
            raise ValueError(f"Unknown projector_optimizer: {projector_optimizer!r}")
        if encoder_optimizer not in ("sgd", "rmsprop"):
            raise ValueError(f"Unknown encoder_optimizer: {encoder_optimizer!r}")
        if router_credit_mode not in ("mean", "zone_addressed"):
            raise ValueError(f"Unknown router_credit_mode: {router_credit_mode!r}")
        if isinstance(logit_scale, bool) or not isinstance(logit_scale, (int, float)):
            raise TypeError("logit_scale must be a finite positive float")
        logit_scale = float(logit_scale)
        if not math.isfinite(logit_scale) or logit_scale <= 0.0:
            raise ValueError("logit_scale must be finite and positive")
        if not isinstance(adaptive_logit_scale_enabled, bool):
            raise TypeError("adaptive_logit_scale_enabled must be a bool")
        self.projector_optimizer = projector_optimizer
        self.encoder_optimizer = encoder_optimizer
        self.router_credit_mode = router_credit_mode
        self.logit_scale = logit_scale
        self.adaptive_logit_scale_enabled = adaptive_logit_scale_enabled
        self.collect_telemetry = bool(collect_telemetry)
        self.projector_weight_decay = float(projector_weight_decay)
        self.projector_rms_decay = float(projector_rms_decay)
        self.projector_rms_eps = float(projector_rms_eps)
        self._projector_rms_state: Optional[torch.Tensor] = None
        self._mesh_vector_rms_state: Optional[torch.Tensor] = None
        self._temporal_rms_state: Optional[torch.Tensor] = None
        # Router closes its own learning loop from tick-aligned credit. The
        # rates stay separate from the readout so router ablation can be run
        # without touching decoder plasticity.
        self.router_credit_enabled = False
        # Installed by the owning Flat organism. The callback maps a token ID
        # to its native VSA SDR and is deliberately outside checkpoint state.
        self.token_code_provider = None
        self.token_vsa_initialized_count = 0
        # Measurement-only switch: freeze the two representation encoders and
        # the mesh/router so a readout parity gate can compare learn_batch with
        # a sequential learn() on a fixed sequence and fixed weights.
        # Acceptance gate needs fixed encoders: parity between learn_batch and
        # a sequential learn() is only defined when the window rows are the
        # same features both paths actually consumed.
        self.representation_updates_enabled = True
        # Separate gates let a post-load warmup adapt only the recurrent Mesh
        # junctions while keeping the learned temporal encoders fixed.
        self.mesh_synapse_updates_enabled = True
        self.projector_updates_enabled = True
        self.freeze_vocab_growth = False
        self.router_credit_lr = 0.01
        self.last_router_credit: Dict[str, object] = {}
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

    def effective_logit_scale(self, cortical_out=None,
                              modulators: Optional[Dict[str, float]] = None) -> float:
        """Return effective readout temperature scale, neutrally centered at nominal NE/ACh.

        With default ``logit_scale=1.0`` and ``adaptive_logit_scale_enabled=False``,
        returns exactly ``1.0``. When adaptive scaling is enabled, NE occupancy
        and ACh modulate logit sharpness causally around nominal (ne=ne_ref, ach=0.5)
        without altering the unit-sphere weights W.
        """
        base = float(getattr(self, "logit_scale", 1.0))
        if not math.isfinite(base) or base <= 0.0:
            raise ValueError("logit_scale must be finite and positive")
        if not bool(getattr(self, "adaptive_logit_scale_enabled", False)):
            return base
        ne_val = None
        ne_ref = 0.3
        ach_val = None
        if isinstance(modulators, dict):
            if "ne" in modulators and modulators["ne"] is not None:
                ne_val = float(modulators["ne"])
            if "ne_baseline" in modulators and modulators["ne_baseline"] is not None:
                ne_ref = float(modulators["ne_baseline"])
            if "ach" in modulators and modulators["ach"] is not None:
                ach_val = float(modulators["ach"])
        if cortical_out is not None and (ne_val is None or ach_val is None):
            frames = tuple(getattr(cortical_out, "zone_event_frames", ()) or ())
            chemistry = getattr(frames[-1], "chemistry", None) if frames else None
            if chemistry is not None:
                g_state = getattr(chemistry, "global_state", {}) or {}
                r_state = getattr(chemistry, "reference_state", {}) or {}
                if ne_val is None and "ne" in g_state:
                    ne_val = float(g_state["ne"])
                if "ne" in r_state and float(r_state["ne"]) > 0.0:
                    ne_ref = float(r_state["ne"])
                if ach_val is None and "ach" in g_state:
                    ach_val = float(g_state["ach"])
        if not math.isfinite(ne_ref) or ne_ref <= 0.0:
            raise ValueError("ne_baseline must be finite and positive")
        if ne_val is None:
            ne_occ = 0.5
        else:
            if not math.isfinite(ne_val) or ne_val < 0.0:
                raise ValueError("NE level must be finite and nonnegative")
            ne_sum = ne_val + ne_ref
            ne_occ = (ne_val / ne_sum if math.isfinite(ne_sum)
                      else 1.0 / (1.0 + ne_ref / ne_val))
        if ach_val is None:
            ach_clamped = 0.5
        else:
            if not math.isfinite(ach_val):
                raise ValueError("ACh level must be finite")
            ach_clamped = max(0.0, min(1.0, ach_val))
        gain = max(0.5, min(2.0, 1.0 + 0.6 * (ne_occ - 0.5) + 0.4 * (ach_clamped - 0.5)))
        return base * gain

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
        require_quiescent_prediction_credit(self, "decoder axis calibration")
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
        require_quiescent_prediction_credit(self, "decoder vocabulary growth")
        if bool(getattr(self, "freeze_vocab_growth", False)):
            raise RuntimeError("Vocabulary growth is frozen during internal warmup")
        provider = getattr(self, "token_code_provider", None)
        if callable(provider):
            from ziwago.cognition.language.role_vsa import token_code_to_projector_column
            columns = [token_code_to_projector_column(
                provider(tid), self.d_features, scale=1.0).to(self.w_projector.device)
                for tid in new]
            init = torch.stack(columns, dim=1)
        else:
            init = torch.randn(self.d_features, len(new), generator=self.generator) * 0.001
        start = len(self.token_ids)
        for i, tid in enumerate(new, start):
            self.token_to_col[tid] = i
            self.token_ids.append(tid)
        self.w_projector = torch.cat((self.w_projector, init.to(self.w_projector.device)), dim=1)
        # Cosine readout: a newly registered token cannot lose to an older
        # column solely because the latter accumulated a larger weight norm.
        # Preserve zero columns, but put every nonzero vocabulary column on the
        # same unit L2 sphere whenever the vocabulary grows.
        column_norms = self.w_projector.norm(dim=0, keepdim=True)
        self.w_projector = self.w_projector / column_norms.clamp_min(1e-12)
        if callable(provider):
            self.token_vsa_initialized_count += len(new)

    def set_token_code_provider(self, provider) -> None:
        """Set the owner-supplied token VSA source used by future W columns."""
        if not callable(provider):
            raise TypeError("token code provider must be callable")
        self.token_code_provider = provider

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
        # Keep raw source activity separate from the final source selected by
        # recurrent mesh competition. A zonal spike can be present while no
        # final Mesh cell is zone-sourced; both facts must remain observable.
        zonal_source_mask_any = False
        zonal_source_mask_count = 0
        # Pre-compute per-frame count tensors and transfer all counts in ONE
        # packed D2H call instead of 2*T blocking .item() stalls per window.
        count_tensors = []
        zonal_slots = []
        winner_slots = []
        for frame in frame_inputs:
            zonal = getattr(frame, "spikes_by_zone", None)
            if isinstance(zonal, torch.Tensor):
                zonal_slots.append(len(count_tensors))
                count_tensors.append(torch.count_nonzero(zonal).to(torch.int64).reshape(()))
            else:
                zonal_slots.append(-1)
            final_mesh_zonal_source_mask = self._final_zonal_source_mask(frame)
            if isinstance(final_mesh_zonal_source_mask, torch.Tensor):
                winner_slots.append(len(count_tensors))
                count_tensors.append(torch.count_nonzero(final_mesh_zonal_source_mask).to(torch.int64).reshape(()))
            else:
                winner_slots.append(-1)
        if count_tensors:
            if len({t.device for t in count_tensors}) == 1:
                host_counts = [int(v) for v in torch.stack(count_tensors).cpu().tolist()]
            else:
                host_counts = [int(t.item()) for t in count_tensors]
        else:
            host_counts = []
        for z_slot, w_slot in zip(zonal_slots, winner_slots):
            if z_slot >= 0:
                tick_source_count = host_counts[z_slot]
                tick_has_zonal_source = tick_source_count > 0
                zonal_source_mask_any = zonal_source_mask_any or tick_has_zonal_source
                zonal_spike_count += tick_source_count
                zonal_source_mask_count += tick_source_count
            else:
                tick_has_zonal_source = False
            if w_slot >= 0:
                winner_observed = True
                tick_winners = host_counts[w_slot]
                has_winner = tick_winners > 0
                has_any_mesh_winner = has_any_mesh_winner or has_winner
                mesh_winner_count += tick_winners
                has_mesh_winner_by_tick.append(has_winner)
            else:
                has_zonal_event = has_zonal_event or tick_has_zonal_source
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
                zonal_source_mask_any = has_zonal_event
                self.last_spike_nonzero = has_zonal_event
                zonal_spike_count = int(torch.count_nonzero(raster).item())
                zonal_source_mask_count = zonal_spike_count
        self.last_zonal_spike_count = zonal_spike_count
        self.last_mesh_winner_count = mesh_winner_count
        self.last_zonal_source_mask_any = zonal_source_mask_any
        self.last_zonal_source_mask_count = zonal_source_mask_count
        self.last_final_mesh_zonal_source_mask_any = has_any_mesh_winner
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
            mesh_vectors = mesh_population_ticks @ self.mesh_vector_encoder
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

    def predict(self, cortical_out, token_ids: Sequence[int], mode: Optional[str] = None,
                *, modulators: Optional[Dict[str, float]] = None) -> torch.Tensor:
        full_ordered = self.token_ids and (token_ids is self.token_ids or
                        (isinstance(token_ids, (list, tuple)) and list(token_ids) == self.token_ids))
        issue_credit = (full_ordered and self.learning_enabled and (mode or self.mode) == "normal"
                        and not torch.is_inference_mode_enabled()
                        and not any(owner is self for owner in _NO_PREDICTION_CREDIT.get()))
        if issue_credit and getattr(cortical_out, "_credit_used", False):
            raise ValueError("Forward already consumed; cannot issue prediction credit again")
        old = _PREDICTIONS.get(self)
        prior = (self.last_features[64:128].detach().clone()
                 if self.requires_prediction_credit else None)
        try:
            features = self.cortical_features(cortical_out, mode)
        except BaseException:
            # A rejected incoming receipt must not erase a still-valid old
            # forward. If a later feature failure already changed stamped
            # evidence, keep no invalid outstanding credit. This is not a
            # rollback of any partial feature state on that failure path.
            if old is not None:
                try:
                    valid = (not getattr(old[0], "_credit_used", False)
                             and old[3] == _credit_stamp(self, old[0], old[2]))
                except Exception:
                    valid = False
                if not valid:
                    _PREDICTIONS.pop(self, None)
            raise
        _PREDICTIONS.pop(self, None)
        self.last_features = features.clone()
        if self.collect_telemetry:
            self.nonzero_feature_tokens = int(getattr(self, "nonzero_feature_tokens", 0)) + int(
                self.last_feature_norm > 0.0)
            self.neural_spike_tokens = int(getattr(self, "neural_spike_tokens", 0)) + int(
                self.last_spike_nonzero)
            self.eventless_tokens = int(getattr(self, "eventless_tokens", 0)) + int(
                not self.last_spike_nonzero)
        read = self.decoder_input(features)
        scale = self.effective_logit_scale(cortical_out, modulators=modulators)
        # A gather over the complete ordered vocabulary copies the entire
        # projector for each token. Keep the sparse/reordered contract below.
        if full_ordered:
            scores = (read.to(self.w_projector) @ self.w_projector).to(features)
            if scale != 1.0:
                scores = scores * scale
            if issue_credit:
                stamp = _credit_stamp(self, cortical_out, scores)
                cortical_out._scored_for_credit = True
                _PREDICTIONS[self] = (cortical_out, prior, scores, stamp, scale)
            return scores
        scores = torch.zeros(len(token_ids), device=features.device)
        known = [(i, self.token_to_col[int(t)]) for i, t in enumerate(token_ids) if int(t) in self.token_to_col]
        if known:
            positions, cols = zip(*known)
            raw_scores = (read.to(self.w_projector)
                          @ self.w_projector[:, list(cols)]).to(features)
            scores[list(positions)] = raw_scores * scale if scale != 1.0 else raw_scores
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

    def _learning_control_preflight(self, task_modulation, modulators):
        """Validate all effective plasticity controls before consuming a score.

        Invalid chemistry must not escape a late float conversion after the
        router, historical dendrites or representation matrices are written.
        Preserve ordinary finite scalar values and the existing gated path.
        """
        try:
            mod = float(task_modulation)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("task_modulation must be finite") from exc
        if not math.isfinite(mod):
            raise ValueError("task_modulation must be finite")
        if not self.learning_enabled or self.mode != "normal" or mod <= 0.0:
            return mod, modulators
        try:
            source = modulators or {}
            controls = {"ach": float(source.get("ach", 0.5))}
            # Preserve the distinction between absent phasic DA (local
            # apical fallback) and explicitly supplied phasic DA. Mesh DA
            # prefers phasic DA when supplied, then tonic DA.
            key = "da_phasic" if "da_phasic" in source else "da"
            controls[key] = float(source.get(key, 0.5))
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("SLL plasticity modulators must be finite scalars") from exc
        if not all(math.isfinite(value) for value in controls.values()):
            raise ValueError("SLL plasticity modulators must be finite scalars")
        return mod, controls

    def learn(self, cortical_out, target_token: int, token_ids: Optional[Sequence[int]] = None,
              task_modulation: float = 1.0,
              modulators: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        self.validate_online_learning()
        task_modulation, modulators = self._learning_control_preflight(task_modulation, modulators)
        receipt = _PREDICTIONS.get(self)
        if getattr(cortical_out, "_credit_used", False):
            raise ValueError("Forward already consumed")
        if receipt is not None and receipt[0] is cortical_out:
            _, previous, scores, stamp = receipt[:4]
            predicted_scale = receipt[4] if len(receipt) > 4 else None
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
            # Keep the exact historical _learn_token kwargs so wrappers/mocks
            # that inspect or intercept _learn_token remain compatible.
            kwargs = ({"coincidence": (previous, scores.detach())} if previous is not None
                      else {"predicted": scores.detach()})
            scale_token = _ACTIVE_PREDICTED_SCALE.set(predicted_scale)
            try:
                return self._learn_token(cortical_out, target_token, self.token_ids,
                                         task_modulation, modulators, **kwargs)
            finally:
                _ACTIVE_PREDICTED_SCALE.reset(scale_token)
        if self.requires_prediction_credit:
            raise RuntimeError("Need this loop's latest full prediction or a frozen LocalProjector")
        if receipt is not None:
            # A standalone unscored population lesson must not advance weights
            # while an unrelated forward still owns the credit boundary.
            if getattr(cortical_out, "_scored_for_credit", False):
                raise ValueError("Stale population prediction")
            raise RuntimeError("Consume outstanding SLL prediction credit before an unscored lesson")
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
            active_scale = _ACTIVE_PREDICTED_SCALE.get()
            scale = (float(active_scale) if active_scale is not None
                     else self.effective_logit_scale(cortical_out, modulators=modulators))
            logits = (coincidence[1] if coincidence is not None else
                      predicted if predicted is not None else (read.to(weights) @ weights).to(features))
            if coincidence is None and predicted is None and scale != 1.0:
                logits = logits * scale
            target_position = self.token_to_col[int(target_token)]
            error = -torch.softmax(logits, dim=0)
            error[target_position] += 1.0
            self.last_loss = float(-torch.log_softmax(logits, dim=0)[target_position])
            # Local transpose credit assignment at the token synapse; no global BPTT.
            device_error = error.to(weights) * scale if scale != 1.0 else error.to(weights)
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
            # Pack per-frame zonal winner flags into one D2H call (T -> 1 sync).
            zonal_any_tensors = []
            zonal_any_slots = []
            for frame in event_frames:
                zonal_source_mask = self._final_zonal_source_mask(frame)
                if isinstance(zonal_source_mask, torch.Tensor):
                    zonal_any_slots.append(len(zonal_any_tensors))
                    zonal_any_tensors.append(zonal_source_mask.any().to(torch.int64).reshape(()))
                else:
                    zonal_any_slots.append(-1)
            if zonal_any_tensors:
                if len({t.device for t in zonal_any_tensors}) == 1:
                    any_host = [bool(v) for v in torch.stack(zonal_any_tensors).cpu().tolist()]
                else:
                    any_host = [bool(t.item()) for t in zonal_any_tensors]
            else:
                any_host = []
            forward_event_mask = [any_host[slot] if slot >= 0 else None for slot in zonal_any_slots]
            if (len(forward_event_mask) == population_credit_by_tick.shape[0]
                    and all(value is not None for value in forward_event_mask)):
                mask = torch.tensor(forward_event_mask, device=population_credit_by_tick.device,
                                    dtype=population_credit_by_tick.dtype)
                population_credit_by_tick = population_credit_by_tick * mask.unsqueeze(-1)
            if event_frames and population_credit_by_tick.shape[0] != len(event_frames):
                raise ValueError("Apical credit must retain one row per physical mesh tick")
            mod = min(2.5, max(0.0, float(task_modulation)))
            # Пункт 1: замыкание цикла обучения на маршрутизаторе. Каждый тик несёт
            # собственный «pre-physiology» вход и собственный набор активных зон,
            # поэтому кредит уходит в строки `w_router` по точному tick_id, а не в
            # мутируемый вход колонки, который к концу dwell уже перезаписан.
            router_credit = ({"rows_updated": 0, "ticks_applied": 0, "credit_abs_total": 0.0,
                              "skipped": ["representation_frozen"]}
                             if not bool(getattr(self, "representation_updates_enabled", True))
                             else self._apply_router_credit(
                                 event_frames, population_credit_by_tick, mod))
            self.last_router_credit = router_credit
            # Keep the aggregate diagnostic for compatibility, but apply each
            # row to the column trace captured at that same physical tick.
            apical = population_credit_by_tick.mean(dim=0).clone().clamp(-1.5, 1.5)
            # Нейрохимия доходит до синапса СВОИМИ каналами, а не одним
            # скаляром: ацетилхолин (мускариновый гейт колонки) и фазовая
            # дофаминовая передача (D1/D2-гейт) идут в апикальную инъекцию
            # ошибки, где для них уже есть места в интерфейсе колонки.
            ach = float((modulators or {}).get("ach", 0.5))
            da_phasic = (modulators or {}).get("da_phasic")
            apical_error_norm_by_zone = {}
            apical_error_norm_sq_by_zone = {}
            project_credit = getattr(
                self.moe_cortex.synaptic_mesh,
                "project_population_credit_to_zone", None)
            if not callable(project_credit):
                raise RuntimeError(
                    "Cortical Synaptic Mesh must provide zone-addressed "
                    "population credit projection")
            # Legacy/partial frames may omit the per-tick gate row. Fall back to
            # the result's own gating weights instead of failing the whole
            # learning step; a real clocked frame always carries its row.
            if event_frames and all(
                    isinstance(getattr(f, "zone_weights", None), torch.Tensor)
                    for f in event_frames):
                frame_weight_rows = torch.stack(
                    [frame.zone_weights for frame in event_frames]
                ).detach().cpu().tolist()
            elif event_frames:
                frame_weight_rows = None
            if event_frames:
                apical_updates = (
                    (frame, population_credit_by_tick[frame_index].clamp(-1.5, 1.5))
                    for frame_index, frame in enumerate(event_frames)
                )
            else:
                # Preserve the pre-clock API for callers that do not provide
                # ZoneEventFrame provenance; the live integrated clock uses
                # the exact per-tick route above.
                frame_weight_rows = None
                apical_updates = ((None, apical),)
            for frame_index, (frame, tick_apical) in enumerate(apical_updates):
                if frame is None or frame_weight_rows is None:
                    frame_weights = cortical_out.gating_weights.detach().cpu().tolist()
                    active_zone_ids = (getattr(frame, "active_zone_ids",
                                               cortical_out.active_expert_ids)
                                       if frame is not None
                                       else cortical_out.active_expert_ids)
                    frame_tick_id = None if frame is None else frame.tick_id
                else:
                    frame_weights = frame_weight_rows[frame_index]
                    active_zone_ids = frame.active_zone_ids
                    frame_tick_id = frame.tick_id
                for cid in active_zone_ids:
                    col = self.moe_cortex.columns[cid]
                    gate = float(frame_weights[cid])
                    local_apical = project_credit(tick_apical, cid)
                    if (not isinstance(local_apical, torch.Tensor)
                            or local_apical.shape[-1] != col.pyr.v_a.shape[-1]):
                        raise ValueError(
                            f"Zone {cid} projected credit must match the column width "
                            f"({col.pyr.v_a.shape[-1]})")
                    gated_local_apical = local_apical * gate
                    eff = col.inject_apical_error(
                        gated_local_apical, f_mod=mod, ach=ach,
                        da_phasic=da_phasic, tick_id=frame_tick_id)
                    key = str(cid)
                    norm_sq = gated_local_apical.detach().float().square().sum()
                    apical_error_norm_sq_by_zone[key] = (
                        apical_error_norm_sq_by_zone.get(key, torch.zeros_like(norm_sq))
                        + norm_sq)
                    # The apical gate is a distinct receiver. Do not replay the
                    # same token credit through basal alpha/w_syn a second time.
                    teach_gate = getattr(col, "learn_apical_gate_for_tick", None)
                    if callable(teach_gate):
                        teach_gate(eff, f_mod=mod * gate, tick_id=frame_tick_id)
                    elif frame_tick_id is None:
                        # Compatibility for older external non-clocked owners.
                        col.dendrite.learn_apical_gate(eff, f_mod=mod * gate)
                    else:
                        # A custom clocked receiver must explicitly accept and
                        # resolve the historical tick. Native columns always
                        # use their versioned receipt path above.
                        col.dendrite.learn_apical_gate(
                            eff, f_mod=mod * gate, tick_id=frame_tick_id)
            apical_error_norm_by_zone = {
                key: float(value.sqrt())
                for key, value in apical_error_norm_sq_by_zone.items()
            }
            freeze_representation = not bool(
                getattr(self, "representation_updates_enabled", True))
            enc_opt = getattr(self, "encoder_optimizer", "sgd")
            enc_rms_decay = float(getattr(self, "projector_rms_decay", 0.99))
            enc_rms_eps = float(getattr(self, "projector_rms_eps", 1e-4))
            encoder_update = (torch.zeros_like(self.temporal_encoder)
                              if freeze_representation
                              else vector_bins.transpose(0, 1) @ latent_credit)
            encoder_update = encoder_update / float(self.temporal_bins)
            temporal_encoder_before = self.temporal_encoder.clone()
            if not freeze_representation:
                temp_step = encoder_update.to(self.temporal_encoder)
                if enc_opt == "rmsprop":
                    temp_rms = getattr(self, "_temporal_rms_state", None)
                    if temp_rms is None or temp_rms.shape != self.temporal_encoder.shape or temp_rms.device != self.temporal_encoder.device:
                        temp_rms = torch.zeros_like(self.temporal_encoder, dtype=torch.float32)
                        self._temporal_rms_state = temp_rms
                    temp_rms.mul_(enc_rms_decay).add_(temp_step.float().square(), alpha=1.0 - enc_rms_decay)
                    temp_step = temp_step / (temp_rms.to(temp_step).sqrt() + enc_rms_eps)
                self.temporal_encoder.add_(temp_step,
                                          alpha=self.learning_rate * 0.1 * mod).clamp_(-2.0, 2.0)
            temporal_encoder_applied_delta_norm = float(
                (self.temporal_encoder - temporal_encoder_before).norm())
            mesh_vector_encoder_update = (
                torch.zeros_like(self.mesh_vector_encoder)
                if freeze_representation
                else population_ticks.transpose(0, 1) @ vector_tick_credit)
            if coincidence is not None and not freeze_representation:
                mesh_vector_encoder_update.add_(binding)
            mesh_vector_encoder_update = mesh_vector_encoder_update / float(self.temporal_bins)
            mesh_vector_encoder_before = self.mesh_vector_encoder.clone()
            if not freeze_representation:
                mesh_step = mesh_vector_encoder_update.to(self.mesh_vector_encoder)
                if enc_opt == "rmsprop":
                    mesh_rms = getattr(self, "_mesh_vector_rms_state", None)
                    if mesh_rms is None or mesh_rms.shape != self.mesh_vector_encoder.shape or mesh_rms.device != self.mesh_vector_encoder.device:
                        mesh_rms = torch.zeros_like(self.mesh_vector_encoder, dtype=torch.float32)
                        self._mesh_vector_rms_state = mesh_rms
                    mesh_rms.mul_(enc_rms_decay).add_(mesh_step.float().square(), alpha=1.0 - enc_rms_decay)
                    mesh_step = mesh_step / (mesh_rms.to(mesh_step).sqrt() + enc_rms_eps)
                self.mesh_vector_encoder.add_(
                    mesh_step,
                    alpha=self.learning_rate * 0.1 * mod).clamp_(-2.0, 2.0)
            mesh_vector_encoder_applied_delta_norm = float(
                (self.mesh_vector_encoder - mesh_vector_encoder_before).norm())
            dopamine = float((modulators or {}).get(
                "da_phasic", (modulators or {}).get("da", 0.5)))
            if not bool(getattr(self, "mesh_synapse_updates_enabled", True)):
                mesh_update_norm = 0.0
            elif credit_indices:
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
            if bool(getattr(self, "projector_updates_enabled", True)):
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
            else:
                readout_update_norm = 0.0
                readout_applied_delta_norm = 0.0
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
                "router_rows_updated": int(router_credit["rows_updated"]),
                "router_credit_ticks": int(router_credit["ticks_applied"]),
                "router_credit_abs_total": float(router_credit["credit_abs_total"]),
                "router_credit_skipped": list(router_credit["skipped"]),
                "apical_error_norm_by_zone": apical_error_norm_by_zone,
                "readout_update_norm": readout_update_norm,
                "readout_applied_delta_norm": readout_applied_delta_norm,
                "mesh_winner_count": int(self.last_mesh_winner_count),
                "updated": True}

    @torch.no_grad()
    def _apply_router_credit(self, event_frames, credit_by_tick, task_modulation: float
                             ) -> Dict[str, object]:
        """Замкнуть локальный кредит декодера на маршрутизатор по тикам.

        Кредит считается в конце dwell, когда `col._last_x_ff` уже перезаписан
        следующими тиками. Поэтому источник входа берётся из самого кадра
        (`ZoneEventFrame.router_input`, снятый до физиологии этого тика), а
        список зон — из `active_zone_ids` того же кадра: роутер получает ровно
        тот вход и ровно тот выбор, который породил этот кредит.
        """
        receipt: Dict[str, object] = {
            "rows_updated": 0, "ticks_applied": 0,
            "credit_abs_total": 0.0, "skipped": [],
        }
        frames = tuple(event_frames or ())
        if not frames or not bool(getattr(self, "router_credit_enabled", False)):
            receipt["skipped"].append("no_frames")
            self.last_router_credit = receipt
            return receipt
        updater = getattr(self.moe_cortex, "update_router", None)
        if not callable(updater):
            receipt["skipped"].append("no_update_router")
            self.last_router_credit = receipt
            return receipt
        lr = float(getattr(self, "router_credit_lr", 0.01))
        mode = str(getattr(self, "router_credit_mode", "mean"))
        project_credit = getattr(
            getattr(self.moe_cortex, "synaptic_mesh", None),
            "project_population_credit_to_zone", None)
        for frame_index, frame in enumerate(frames):
            if frame_index >= credit_by_tick.shape[0]:
                receipt["skipped"].append(f"credit_window_short:{getattr(frame, 'tick_id', frame_index)}")
                continue
            ids = [int(cid) for cid in (getattr(frame, "active_zone_ids", ()) or ())]
            router_input = getattr(frame, "router_input", None)
            if not ids:
                receipt["skipped"].append(f"no_active_ids:{getattr(frame, 'tick_id', frame_index)}")
                continue
            if not isinstance(router_input, torch.Tensor):
                # Кадр без сохранённого входа не обучает роутер: подстановка
                # текущего входа колонки была бы кредитом не тому тику.
                receipt["skipped"].append(f"no_router_input:{getattr(frame, 'tick_id', frame_index)}")
                continue
            tick_credit = credit_by_tick[frame_index].detach().float()
            if mode == "zone_addressed" and callable(project_credit):
                spikes = getattr(frame, "spikes_by_zone", None)
                zone_weights = getattr(frame, "zone_weights", None)
                tick_applied = False
                for cid in ids:
                    if not isinstance(spikes, torch.Tensor) or cid >= spikes.shape[0]:
                        receipt["skipped"].append(f"no_zone_spikes:{getattr(frame, 'tick_id', frame_index)}:{cid}")
                        continue
                    zone_spike = spikes[cid].detach().float().reshape(-1)
                    spike_mass = float(zone_spike.abs().sum())
                    if spike_mass <= 0.0:
                        receipt["skipped"].append(f"silent_zone:{getattr(frame, 'tick_id', frame_index)}:{cid}")
                        continue
                    local_credit = project_credit(tick_credit, cid).detach().float().reshape(-1)
                    if local_credit.shape != zone_spike.shape:
                        receipt["skipped"].append(f"zone_shape_mismatch:{getattr(frame, 'tick_id', frame_index)}:{cid}")
                        continue
                    gate = (float(zone_weights[cid])
                            if isinstance(zone_weights, torch.Tensor) and cid < zone_weights.numel()
                            else 1.0)
                    zone_delta = float((local_credit @ zone_spike) / spike_mass) * gate
                    if not math.isfinite(zone_delta):
                        receipt["skipped"].append(f"nonfinite_credit:{getattr(frame, 'tick_id', frame_index)}:{cid}")
                        continue
                    if abs(zone_delta) < 1e-9:
                        receipt["skipped"].append(f"zero_credit:{getattr(frame, 'tick_id', frame_index)}:{cid}")
                        continue
                    outcome = updater(router_input, [cid], zone_delta, lr=lr,
                                      f_mod=float(task_modulation))
                    receipt["rows_updated"] += int(outcome.get("updated_rows", 0))
                    receipt["credit_abs_total"] += abs(zone_delta)
                    tick_applied = True
                if tick_applied:
                    receipt["ticks_applied"] += 1
                continue
            delta = float(tick_credit.mean())
            if not math.isfinite(delta):
                receipt["skipped"].append(f"nonfinite_credit:{getattr(frame, 'tick_id', frame_index)}")
                continue
            if abs(delta) < 1e-9:
                receipt["skipped"].append(f"zero_credit:{getattr(frame, 'tick_id', frame_index)}")
                continue
            outcome = updater(router_input, ids, delta, lr=lr,
                              f_mod=float(task_modulation))
            receipt["rows_updated"] += int(outcome.get("updated_rows", 0))
            receipt["ticks_applied"] += 1
            receipt["credit_abs_total"] += abs(delta)
        self.last_router_credit = receipt
        return receipt

    def _validate_batch_window(self, window) -> torch.Tensor:
        """Привести окно позиций к [B, L, d_features] без скрытой пересборки."""
        if not torch.is_tensor(window):
            raise TypeError("learn_batch window must be a tensor")
        w = window
        if w.dim() == 2:
            w = w.unsqueeze(0)
        if w.dim() != 3:
            raise ValueError("learn_batch window must be [B, L, d_features]")
        if int(w.shape[-1]) != int(self.d_features):
            raise ValueError(
                f"learn_batch window must carry {self.d_features} features per position")
        if int(w.shape[0]) < 1 or int(w.shape[1]) < 1:
            raise ValueError("learn_batch window needs at least one position")
        return w.detach().to(self.last_features)

    def _batch_targets(self, targets, shape) -> torch.Tensor:
        tgt = torch.as_tensor(targets)
        if tgt.dim() == 1:
            if int(tgt.shape[0]) != int(shape[1]):
                raise ValueError("learn_batch targets must pair with the position axis")
            tgt = tgt.unsqueeze(0).expand(int(shape[0]), -1)
        if tuple(tgt.shape) != (int(shape[0]), int(shape[1])):
            raise ValueError("learn_batch targets must match [B, L]")
        if tgt.dtype.is_floating_point:
            if not bool((tgt == tgt.round()).all()):
                raise ValueError("learn_batch targets must be token ids")
        return tgt.to(torch.long)

    @torch.no_grad()
    def learn_batch(self, window, targets, token_ids: Optional[Sequence[int]] = None,
                    task_modulation: float = 1.0,
                    modulators: Optional[Dict[str, float]] = None,
                    outs_window=None, event_mask=None) -> Dict[str, object]:
        """Пакетное обучение по окну позиций ``[B, L, 516]``.

        Окно — уже собранные признаки тех же ``mesh_vector_encoder`` и
        ``temporal_encoder``. Никакого обходного пути «эмбеддинг → логиты»:
        логиты по-прежнему считаются как ``decoder_input(features) @ w_projector``
        и кредит идёт через транспонирование того же отображения. N-граммы не
        участвуют: окно не порождает и не читает n-граммные признаки.

        Кредит применяется строго в порядке позиций. Порядок обязателен: локальное
        правило чтения — ранговое обновление на позицию, и сумма обновлений в
        другом порядке не равна последовательности (именно это и проверяет гейт
        паритета с ``learn()``, rtol=1e-4, atol=1e-5).

        ``outs_window`` (опционально) — список ``[B][L]`` кортикальных результатов
        этой же последовательности. Тогда позиция проходит полный путь
        ``learn()``: апикальный кредит по тикам, энкодеры, меш и роутер. Без него
        обучается только чтение: у позиции нет тиковых свидетельств
        (eligibility), и подставлять кредит «чужому» dwell было бы подлогом.
        """
        w = self._validate_batch_window(window)
        tgt = self._batch_targets(targets, w.shape)
        if not self.learning_enabled or self.mode != "normal":
            return {"status": "learning_disabled", "positions": int(tgt.numel()),
                    "updated": 0, "losses": [], "per_position": []}
        if outs_window is not None:
            if len(outs_window) != int(w.shape[0]):
                raise ValueError("outs_window must carry one row per batch element")
            for row in outs_window:
                if len(row) != int(w.shape[1]):
                    raise ValueError("outs_window must carry one result per position")
        mask = None
        if event_mask is not None:
            mask = torch.as_tensor(event_mask, dtype=torch.bool)
            if tuple(mask.shape) != tuple(tgt.shape):
                raise ValueError("learn_batch event_mask must match [B, L]")
        mod = min(2.5, max(0.0, float(task_modulation)))
        if not math.isfinite(float(task_modulation)):
            raise ValueError("task_modulation must be finite")
        if outs_window is not None:
            mod, modulators = self._learning_control_preflight(mod, modulators)
        ids = list(self.token_ids) if token_ids is None else list(token_ids)
        self.ensure_tokens(ids + [int(t) for t in tgt.reshape(-1).tolist()])
        receipts: list = []
        losses: list = []
        updated = 0
        for b in range(int(w.shape[0])):
            for l in range(int(w.shape[1])):
                if mask is not None and not bool(mask[b, l]):
                    receipts.append({"position": [b, l], "status": "masked",
                                     "updated": False})
                    continue
                if outs_window is not None:
                    out = outs_window[b][l]
                    receipt = self.learn(out, int(tgt[b, l]), ids, mod, modulators)
                    features = self.last_features
                else:
                    receipt = self._learn_batch_readout(
                        w[b, l], int(tgt[b, l]), mod)
                    features = self.last_features
                row_features = w[b, l].detach().float()
                if int(tgt[b, l]) not in self.token_to_col:
                    raise ValueError("learn_batch target left the vocabulary")
                delta = float((features.detach().float() - row_features).abs().max()) \
                    if outs_window is not None else 0.0
                if outs_window is not None and delta > 1e-6:
                    raise ValueError(
                        "Window row does not match this position's own features; "
                        "recompute it through the same encoders")
                entry = dict(receipt or {})
                entry["position"] = [b, l]
                entry["window_feature_delta"] = delta
                receipts.append(entry)
                if entry.get("loss") is not None:
                    losses.append(float(entry["loss"]))
                updated += int(bool(entry.get("updated")))
        return {"status": "scored" if updated else "not_updated",
                "positions": int(tgt.numel()), "updated": updated,
                "losses": losses,
                "loss_mean": (sum(losses) / len(losses)) if losses else None,
                "per_position": receipts,
                "mesh_credit": "per_position" if outs_window is not None else "readout_only"}

    def _learn_batch_readout(self, features: torch.Tensor, target_token: int,
                             mod: float) -> Dict[str, object]:
        """Локальный кредит чтения для одной позиции окна (без тикового меша)."""
        if mod <= 0.0:
            return {"loss": None, "updated": False, "skip_reason": "gated"}
        row = features.detach().to(self.last_features).clone()
        if not bool(torch.isfinite(row).all()):
            raise ValueError("learn_batch position features must be finite")
        if not bool(getattr(self, "projector_updates_enabled", True)):
            self.last_features = row.clone()
            return {"loss": None, "updated": False,
                    "skip_reason": "projector_frozen",
                    "readout_update_norm": 0.0,
                    "readout_applied_delta_norm": 0.0}
        weights = self.w_projector
        read = self.decoder_input(row)
        logits = (read.to(weights) @ weights).to(row)
        target_position = self.token_to_col[int(target_token)]
        error = -torch.softmax(logits, dim=0)
        error[target_position] += 1.0
        self.last_loss = float(-torch.log_softmax(logits, dim=0)[target_position])
        device_error = error.to(weights)
        opt = getattr(self, "projector_optimizer", "sgd")
        rms_state = getattr(self, "_projector_rms_state", None)
        if opt == "rmsprop" and (rms_state is None
                                 or rms_state.shape != (self.w_projector.size(1),)):
            rms_state = torch.zeros(self.w_projector.size(1), dtype=torch.float32,
                                    device=self.w_projector.device)
            self._projector_rms_state = rms_state
        readout_update_norm, applied = _update_projector(
            self.w_projector, read, device_error, self.learning_rate * mod,
            optimizer=opt,
            weight_decay=float(getattr(self, "projector_weight_decay", 0.0)),
            rms_state=rms_state,
            rms_decay=float(getattr(self, "projector_rms_decay", 0.99)),
            rms_eps=float(getattr(self, "projector_rms_eps", 1e-4)))
        self.last_features = row.clone()
        self.last_token_error = error.clone()
        self.total_updates += 1
        return {"loss": self.last_loss, "updated": True,
                "predicted_before_update": int(self.token_ids[int(logits.argmax())]),
                "readout_update_norm": readout_update_norm,
                "readout_applied_delta_norm": applied,
                "mesh_credit_event_ticks": 0}

    def step(self, x_in: torch.Tensor, token_ids: Sequence[int], target_token: Optional[int] = None,
             learn: bool = False, task_modulation: float = 1.0, mode: Optional[str] = None,
             cortical_step=None):
        do_learn = bool(learn and self.learning_enabled and self.mode == "normal"
                        and (mode is None or mode == "normal"))
        if do_learn and target_token is not None:
            # A malformed supervised gain must fail before vocabulary changes
            # or a caller-provided physical cortical_step advances the clock.
            self._learning_control_preflight(task_modulation, None)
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
            "last_zonal_source_mask_any", "last_zonal_source_mask_count",
            "last_final_mesh_zonal_source_mask_any",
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

    def load_dynamic_state_dict(self, state: Dict[str, object], *, generator_memo=None) -> None:
        require_quiescent_prediction_credit(self, "SLL dynamic state restore")
        load_runtime_paths(self, state, reuse_current_tensors=True, generator_memo=generator_memo)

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
        if "logit_scale" in state:
            ls = state["logit_scale"]
            if (isinstance(ls, bool) or not isinstance(ls, (int, float))
                    or not math.isfinite(float(ls)) or float(ls) <= 0.0):
                raise ValueError("logit_scale checkpoint setting must be finite and positive")
        if ("adaptive_logit_scale_enabled" in state
                and not isinstance(state["adaptive_logit_scale_enabled"], bool)):
            raise ValueError("adaptive_logit_scale_enabled checkpoint setting must be bool")
        if ("router_credit_mode" in state
                and state["router_credit_mode"] not in ("mean", "zone_addressed")):
            raise ValueError("router_credit_mode checkpoint setting is invalid")
        if ("encoder_optimizer" in state
                and state["encoder_optimizer"] not in ("sgd", "rmsprop")):
            raise ValueError("encoder_optimizer checkpoint setting is invalid")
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
                        remove_missing_attributes: bool = False,
                        copy_checkpoint_tensors: bool = False, *, generator_memo=None) -> None:
        require_quiescent_prediction_credit(self, "SLL state restore")
        self.validate_state_dict(state)
        # Old checkpoints do not contain this newly introduced option. Keep the
        # constructor/config value in that case, even in strict restore mode.
        pool_before_projection = bool(getattr(self, "pool_before_projection", False))
        logit_scale = float(getattr(self, "logit_scale", 1.0))
        adaptive_logit_scale_enabled = bool(getattr(self, "adaptive_logit_scale_enabled", False))
        router_credit_mode = str(getattr(self, "router_credit_mode", "mean"))
        encoder_optimizer = str(getattr(self, "encoder_optimizer", "sgd"))
        restored = load_runtime_tree(
            {k: v for k, v in vars(self).items() if k != "moe_cortex"},
            state,
            _generator_memo=generator_memo,
            # Как и в moe_cortex: восстановление идёт в живые тензоры, иначе
            # лёгкий снимок клонировался бы целиком при откате.
            _reuse_current_tensors=True,
            _remove_missing_attributes=remove_missing_attributes,
            _copy_checkpoint_tensors=copy_checkpoint_tensors,
        )
        for key in list(vars(self)):
            if key != "moe_cortex" and key not in restored and not callable(getattr(self, key)):
                delattr(self, key)
        for key, val in restored.items():
            setattr(self, key, val)
        if "pool_before_projection" not in state:
            self.pool_before_projection = pool_before_projection
        if "logit_scale" not in state:
            self.logit_scale = logit_scale
        if "adaptive_logit_scale_enabled" not in state:
            self.adaptive_logit_scale_enabled = adaptive_logit_scale_enabled
        if "router_credit_mode" not in state:
            self.router_credit_mode = router_credit_mode
        if "encoder_optimizer" not in state:
            self.encoder_optimizer = encoder_optimizer
        # A restore over a calibrated owner must never contaminate an old
        # checkpoint. The default non-strict loader retains missing fields.
        if "decoder_axis" not in state:
            vars(self).pop("decoder_axis", None)

    def attach_stop_gate(self, stop_gate) -> None:
        """Attach an opt-in independent post-Mesh StopDecisionGate (does not alter predict())."""
        if not callable(getattr(stop_gate, "stop_probability", None)):
            raise TypeError("stop_gate must expose stop_probability(features)")
        self._attached_stop_gate = stop_gate

    def attach_factorized_readout(self, readout) -> None:
        """Attach an opt-in FactorizedSpikeReadout (does not alter predict())."""
        if not callable(getattr(readout, "full_log_probs", None)):
            raise TypeError("readout must expose full_log_probs(features)")
        self._attached_factorized_readout = readout

    def optional_head_diagnostics(self, features: Optional[torch.Tensor] = None) -> Dict[str, object]:
        """Read-only diagnostics from opt-in StopDecisionGate / FactorizedSpikeReadout."""
        feat = self.last_features if features is None else features
        out: Dict[str, object] = {}
        gate = getattr(self, "_attached_stop_gate", None)
        if gate is not None:
            out["stop_prob"] = float(gate.stop_probability(feat))
        fact = getattr(self, "_attached_factorized_readout", None)
        if fact is not None:
            lp = fact.full_log_probs(feat)
            out["factorized_top1_token"] = int(lp.argmax().item())
            out["factorized_top1_logp"] = float(lp.max().item())
        return out

"""Compact SLL with an afferent trace sampled at real cortical event times.

Frozen representation epochs train W via LocalProjector. Online coincidence-v1
uses the local transpose of its actual feature map after one live prediction.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.cortex.moe_cortex import ZoneEventFrame
from .speech_trace import grounded_zone_trace, source_clock_binding


class CoincidenceLanguageLoop(SpikingLanguageLoop):
    ARCHITECTURE = "mesh-coincidence-v1-64x2-history"
    SOURCE_CLOCK = "mesh-coincidence-v2-source-clock-onset"
    UNIT_POPULATION = "mesh-coincidence-v2-unit-population-onset"
    CELL_CONTACTS = "mesh-coincidence-v3-cell-contacts-onset"
    CELL_CARRIER = "mesh-coincidence-v3-cell-carrier-onset"
    VOLTAGE_CONTACT = "mesh-coincidence-v4-voltage-contact"
    VOLTAGE_CARRIER = "mesh-coincidence-v4-voltage-carrier"
    ROLE_PRODUCT = "mesh-coincidence-v5-role-product"
    ALIGNED_PRODUCT = "mesh-coincidence-v5-aligned-role-product"
    PARTNER_TRACE = "mesh-coincidence-v6-partner-trace"
    EVENT_FOCUS = "mesh-coincidence-v7-event-focus"
    DETAIL_TRACE = "mesh-coincidence-v8-detail-trace"
    IDENTITY_TRACE = "mesh-coincidence-v9-identity-trace"
    SCENE = "mesh-coincidence-v10-scene-continuity"
    requires_language_onset = True
    stop_on_zonal_event = False

    def __init__(self, moe_cortex, seed: int = 19,
                 collect_telemetry: bool = False):
        if (moe_cortex.n_in != 64 or moe_cortex.neurons_per_column < 128
                or moe_cortex.neurons_per_column % 128):
            raise ValueError("Coincidence SLL requires 64 inputs and whole groups of 128 Mesh cells")
        super().__init__(moe_cortex, seed=seed,
                         collect_telemetry=collect_telemetry)
        self.architecture_id = self.ARCHITECTURE
        self.moe_cortex.capture_zone_afferents = True
        self.trace_control = "native"
        # Set only around a live SLL prediction by the role-VSA input adapter.
        # The feature is consumed together with the actual post-Mesh bins.
        self._active_role_aligned_trace = None

    @property
    def uses_partner_trace(self):
        return self.architecture_id in (self.PARTNER_TRACE, self.EVENT_FOCUS, self.DETAIL_TRACE, self.IDENTITY_TRACE,self.SCENE)

    @property
    def uses_detail_trace(self):
        return self.architecture_id in (self.DETAIL_TRACE,self.IDENTITY_TRACE)

    @property
    def event_extension_dim(self):
        if self.architecture_id in (self.IDENTITY_TRACE,self.SCENE):
            return 4 * 64
        return 3 * 64 if self.architecture_id == self.DETAIL_TRACE else 0

    @property
    def trace_shape(self):
        return (5 if self.architecture_id == self.IDENTITY_TRACE else 3, 64)

    def select_onset_code(self, code):
        """One-time choice before learning; equal widths do not imply compatible W."""
        if self.token_ids or self.uses_partner_trace:
            raise ValueError("An existing projector cannot change its onset code")
        versions = {"native": self.ARCHITECTURE, "source-clock": self.SOURCE_CLOCK,
                    "unit-population": self.UNIT_POPULATION, "cell-contacts": self.CELL_CONTACTS,
                    "cell-carrier": self.CELL_CARRIER, "voltage-contact": self.VOLTAGE_CONTACT,
                    "voltage-carrier": self.VOLTAGE_CARRIER, "role-product": self.ROLE_PRODUCT,
                    "aligned-product": self.ALIGNED_PRODUCT, "partner-trace": self.PARTNER_TRACE,
                    "event-focus": self.EVENT_FOCUS, "detail-trace": self.DETAIL_TRACE,
                    "identity-trace": self.IDENTITY_TRACE,"scene-continuity": self.SCENE}
        if code not in versions:
            raise ValueError("Unknown onset code")
        self.architecture_id = versions[code]
        if self.uses_partner_trace:
            self.partner_trace = self.last_features.new_zeros(128)
        if self.event_extension_dim:
            self.d_features += self.event_extension_dim
            self.w_projector = self.w_projector.new_empty(self.d_features, 0)
            self.last_features = self.last_features.new_zeros(self.d_features)
            self.constant_features = F.normalize(torch.ones_like(self.last_features), dim=0)
            self.shuffle_indices = torch.randperm(self.d_features, generator=self.generator)
        if self.uses_detail_trace:
            self.detail_trace = self.last_features.new_zeros(self.trace_shape)
            self.detail_pending = torch.zeros_like(self.detail_trace)
            self.detail_gate = self.last_features.new_zeros(129,3)
            self.detail_pooling = "mean"
        self.moe_cortex.capture_cell_contacts = self.architecture_id in (
            self.CELL_CONTACTS, self.CELL_CARRIER)
        self.moe_cortex.capture_query_integration = self.architecture_id in (
            self.VOLTAGE_CONTACT, self.VOLTAGE_CARRIER)
        self.moe_cortex._query_integration = None

    def validate_state_dict(self, state):
        super().validate_state_dict(state)
        if self.architecture_id == self.EVENT_FOCUS:
            from .event_focus import validate_focus
            validate_focus(state.get("role_basis"))
        elif self.architecture_id in (self.ROLE_PRODUCT, self.ALIGNED_PRODUCT, self.PARTNER_TRACE, self.DETAIL_TRACE, self.IDENTITY_TRACE,self.SCENE):
            from .role_product import validate_product
            validate_product(state.get("role_basis"))
        elif "role_basis" in state:
            raise ValueError("Unexpected calibration for a different onset architecture")
        if self.architecture_id == self.ALIGNED_PRODUCT or (self.uses_partner_trace and self.architecture_id!=self.SCENE):
            from .role_product import validate_transport
            validate_transport(state.get("event_correction"))
        elif "event_correction" in state:
            raise ValueError("Unexpected event correction")
        if self.uses_partner_trace:
            from .partner_trace import validate_gate, validate_trace
            validate_gate(state.get("partner_gate"))
            validate_trace(state.get("partner_trace"))
        elif "partner_trace" in state or "partner_gate" in state:
            raise ValueError("Unexpected partner memory")
        if self.uses_detail_trace:
            from .detail_trace import check
            check(state.get("detail_trace"), self.trace_shape)
            check(state.get("detail_pending"), self.trace_shape)
            check(state.get("detail_gate"), (129,3))
            check(state.get("last_features"), (self.d_features,))
            if state.get("detail_pooling") not in ("mean","sum"):
                raise ValueError("Invalid detail pooling")
        elif any(k in state for k in ("detail_gate","detail_trace","detail_pending")):
            raise ValueError("Unexpected detail memory")

    def export_dynamic_state_dict(self):
        snapshot = super().export_dynamic_state_dict()
        if self.architecture_id == self.EVENT_FOCUS:
            snapshot["focus_layout"] = self.architecture_id
        if self.uses_partner_trace:
            snapshot["paths"].append(("partner_trace",))
            snapshot["values"].append(self.partner_trace.detach().clone())
        if self.architecture_id==self.SCENE:
            snapshot["scene_layout"]=self.SCENE
        if self.uses_detail_trace:
            snapshot["detail_layout"] = (self.architecture_id, self.detail_pooling)
            for name in ("detail_trace","detail_pending"):
                snapshot["paths"].append((name,))
                snapshot["values"].append(getattr(self,name).detach().clone())
        return snapshot

    def load_dynamic_state_dict(self, state, *, generator_memo=None):
        if not isinstance(state,dict) or len(state.get("paths",())) != len(state.get("values",())):
            raise ValueError("Invalid SLL dynamic state")
        expected = self.EVENT_FOCUS if self.architecture_id == self.EVENT_FOCUS else None
        if state.get("focus_layout") != expected:
            raise ValueError("Incompatible event-focus branch")
        if state.get("scene_layout") != (self.SCENE if self.architecture_id==self.SCENE else None):
            raise ValueError("Incompatible scene branch")
        expected_detail = (self.architecture_id, self.detail_pooling) if self.uses_detail_trace else None
        if state.get("detail_layout") != expected_detail:
            raise ValueError("Incompatible detail branch layout")
        matches = [i for i, path in enumerate(state.get("paths", ())) if tuple(path)==("partner_trace",)]
        if len(matches) != int(self.uses_partner_trace):
            raise ValueError("Snapshot and partner memory layout differ")
        if matches:
            from .partner_trace import validate_trace
            validate_trace(state["values"][matches[0]])
        detail_paths = ("detail_trace","detail_pending")
        for name in detail_paths:
            values = [v for p,v in zip(state["paths"],state["values"]) if tuple(p)==(name,)]
            if len(values) != int(self.uses_detail_trace):
                raise ValueError("Incompatible detail branch")
            if values:
                from .detail_trace import check
                check(values[0], self.trace_shape)
        if self.event_extension_dim:
            from .detail_trace import check
            features = [v for p,v in zip(state["paths"],state["values"]) if tuple(p)==("last_features",)]
            if len(features)!=1:
                raise ValueError("Missing or duplicate SLL history")
            check(features[0], (self.d_features,))
        super().load_dynamic_state_dict(state, generator_memo=generator_memo)

    def predict(self, cortical_out, token_ids, mode=None):
        scores = super().predict(cortical_out, token_ids, mode)
        if self.uses_partner_trace and cortical_out.language_onset:
            # Commit once, after a real prediction. Merely inspecting the features
            # cannot overwrite the register. A silent new utterance clears it.
            from .partner_trace import counterpart
            if (self.last_spike_nonzero and (mode or self.mode) == "normal" and
                    self.trace_control != "no-post"):
                self.partner_trace.copy_(counterpart(self.last_features[384:512]))
            else:
                self.partner_trace.zero_()
            if self.uses_detail_trace:
                from .detail_trace import commit
                self.detail_trace.zero_()
                if (self.last_spike_nonzero and (mode or self.mode) == "normal"
                        and self.trace_control not in {"no-post","no-history"}):
                    self.detail_trace[:3].copy_(commit(self.detail_pending[:3], cortical_out.zone_event_frames,
                                                       pooling=self.detail_pooling))
                    if self.architecture_id == self.IDENTITY_TRACE:
                        from .identity_field import bind
                        self.detail_trace[3:].copy_(bind(self.detail_pending[3:],self.last_features[:64]))
                self.detail_pending.zero_()
        return scores

    requires_prediction_credit = True

    def validate_online_learning(self):
        from .scalable_events import validate_code
        validate_code(self)

    def learn_prediction(self, out, target, ids, logits, previous, *, task_modulation, modulators):
        """Compatibility adapter. External values can verify but never replace a forward."""
        from ziwago.cortex.spiking_language import _PREDICTIONS
        self.validate_online_learning()
        receipt = _PREDICTIONS.get(self)
        if (receipt is None or receipt[0] is not out or not torch.equal(receipt[1], previous)
                or not torch.equal(receipt[2], logits)):
            raise ValueError("Invalid or consumed coincidence forward")
        return self.learn(out, target, ids, task_modulation, modulators)

    def feature_component_telemetry(self):
        stats = super().feature_component_telemetry()
        stats["architecture"] = self.architecture_id
        stats["trace_control"] = self.trace_control
        if self.uses_partner_trace:
            stats["partner_trace_norm"] = float(self.partner_trace.norm())
        if self.architecture_id==self.SCENE:
            stats["scene_partner_read"]=float(self.last_features[516:644].norm())
            stats["scene_transition_read"]=float(self.last_features[644:].norm())
        if self.uses_detail_trace:
            stats["detail_trace_norms"] = self.detail_trace.norm(dim=1).tolist()
            stats["detail_read_norms"] = self.last_features[-self.event_extension_dim:].view(-1,64).norm(dim=1).tolist()
        for key, block in zip(("afferent", "history", "transition", "population"),
                              self.last_features[:512].split((64, 64, 256, 128)), strict=True):
            stats[key + "_norm"] = float(block.norm())
        return stats

    @torch.no_grad()
    def cortical_features(self, cortical_out, mode=None):
        onset = getattr(cortical_out, "language_onset", None)
        if type(onset) is not bool:
            raise ValueError("Missing or invalid language_onset at the utterance boundary")
        mode = self.mode if mode is None else mode
        if mode not in self.MODES:
            raise ValueError(f"Unknown cortical ablation mode: {mode}")
        if self.trace_control not in {"native", "no-history", "no-post", "rotate-ff"}:
            raise ValueError(f"Unknown coincidence control: {self.trace_control}")

        # Admit physical receipt geometry before the parent commits its
        # observable Mesh bins, clock and event metadata. Otherwise invalid
        # evidence can throw only after overwriting the previous observation.
        frames = tuple(getattr(cortical_out, "zone_event_frames", ()))
        if not frames or any(getattr(f, "spikes_by_zone", None) is None for f in frames):
            raise ValueError("Coincidence SLL requires physical zone frames")
        field = grounded_zone_trace(frames, n_zones=self.moe_cortex.n_columns,
                                    width=64, bins=self.temporal_bins,
                                    expected_population=self.mesh_population_size)
        # Real ZoneEventFrame metadata were already checked by the grounding
        # helper. Preserve the historical same-tick check for lightweight
        # arithmetic/probe rows that lack the complete native receipt schema.
        for frame in frames:
            if isinstance(frame, ZoneEventFrame):
                continue
            spikes = frame.spikes_by_zone
            if spikes.shape != (self.moe_cortex.n_columns, 1, self.mesh_population_size):
                raise ValueError("Invalid zone raster shape")
            winning = frame.mesh_final_source[0]
            zones = winning[winning >= 0].long()
            if zones.numel() and not (spikes[:, 0] > 0).any(1)[zones].all():
                raise ValueError("Final zonal winner without a same-tick cortical spike")
        role_trace = self._active_role_aligned_trace
        role_bins = None
        if role_trace is not None and mode == "normal":
            if (not torch.is_tensor(role_trace) or role_trace.is_complex()
                    or role_trace.layout != torch.strided or role_trace.is_quantized
                    or tuple(role_trace.shape) not in ((8,256),(2048,))
                    or not bool((torch.isfinite(role_trace) & (role_trace >= 0)).all())):
                raise ValueError("active role trace must be finite nonnegative [8,256] VSA bins")
            # Native parent projections are FP32. Transfer first, as in the
            # original role gate, so valid receiver arithmetic is unchanged.
            activity = getattr(frames[0], "mesh_activity", None)
            role_bins = role_trace.to(
                device=activity.device if torch.is_tensor(activity) else role_trace.device,
                dtype=torch.float32).reshape(8,256).sum(0)
            if not bool(torch.isfinite(role_bins).all()):
                raise ValueError("active role trace is not representable in FP32 pooled bins")
        # The parent evaluates the real final-source gate, ticks, E and T.
        # Its normalized population direction is NOT a second token vote.
        native = super().cortical_features(cortical_out, mode="normal")
        if tuple(f.tick_id for f in frames) != self.last_mesh_vector_tick_ids:
            raise ValueError("Mesh clock mismatch")
        if not self.last_spike_nonzero or mode == "disabled":
            features = native.new_zeros(self.d_features)
        elif mode == "constant":
            features = self.constant_features.to(native)
        else:
            features = self._event_code(field, onset, native[-self.rate_feature_dim:])
            # Only the existing population block at utterance onset changes.
            # The history for the next token lives in coordinates 64:128.
            if onset and self.trace_control != "no-post":
                population = features[384:512]
                if self.architecture_id == self.SOURCE_CLOCK:
                    population.copy_(source_clock_binding(
                        frames, self.mesh_vector_encoder, self.temporal_encoder))
                elif self.architecture_id == self.UNIT_POPULATION:
                    population.copy_(F.normalize(population, dim=0))
                elif self.architecture_id in (self.CELL_CONTACTS, self.CELL_CARRIER):
                    from .cell_binding import bind_contacts
                    if self.architecture_id == self.CELL_CARRIER:
                        population.copy_(bind_contacts(frames, control="zone"))
                    else:
                        population.copy_(bind_contacts(frames))
                elif self.architecture_id in (self.VOLTAGE_CONTACT, self.VOLTAGE_CARRIER):
                    from .cell_binding import bind_voltage
                    kind = "contact" if self.architecture_id == self.VOLTAGE_CONTACT else "carrier"
                    population.copy_(bind_voltage(frames, representation=kind))
                elif self.architecture_id == self.EVENT_FOCUS:
                    from .event_focus import focus_product
                    population.copy_(focus_product(features[:64], getattr(self, "role_basis", None)))
                elif self.architecture_id in (self.ROLE_PRODUCT,self.ALIGNED_PRODUCT,self.PARTNER_TRACE,self.DETAIL_TRACE,self.IDENTITY_TRACE,self.SCENE):
                    from .role_product import role_product
                    population.copy_(role_product(features[:64], getattr(self, "role_basis", None)))
            elif (not onset and self.uses_partner_trace and self.architecture_id!=self.SCENE
                  and self.trace_control not in {"no-post","no-history"}):
                from .partner_trace import read_population
                features[384:512].copy_(read_population(features,self.partner_trace,self.partner_gate))
            if self.architecture_id==self.SCENE:
                from .partner_trace import scene_read
                extra=features.new_zeros(self.event_extension_dim)
                if not onset and self.trace_control not in {"no-post","no-history"}:
                    extra=scene_read(features,self.partner_trace,self.partner_gate)
                features=torch.cat((features,extra))
            if self.uses_detail_trace:
                from .detail_trace import read
                extra = features.new_zeros(self.event_extension_dim)
                if self.trace_control not in {"no-post","no-history"}:
                    if not onset:
                        extra[:192] = read(features, self.detail_trace[:3], self.detail_gate)
                    if self.architecture_id == self.IDENTITY_TRACE:
                        from .identity_field import bind
                        from .partner_trace import activation
                        if onset:
                            extra[192:] = bind(self.detail_pending[3:],features[:64])[0]
                        else:
                            extra[192:] = self.detail_trace[4]*activation(features,self.partner_gate).to(features)
                features = torch.cat((features,extra))
            if role_bins is not None:
                # Optional aligned trace is gated by this actual post-Mesh
                # carrier; it is not evidence that the external role code
                # itself was transported independently by cortical zones.
                # Non-FP32 synthetic test/probe stages keep their prior math.
                if role_bins.dtype != features.dtype or role_bins.device != features.device:
                    role_bins = role_trace.to(features).reshape(8, 256).sum(0)
                mesh_bins = self.last_mesh_vector_bins.to(features)
                if mesh_bins.ndim != 2 or mesh_bins.shape[1] != 256:
                    raise ValueError("role binding requires post-Mesh [ticks,256] bins")
                mesh_support = (mesh_bins.abs().mean(0) if mesh_bins.shape[0]
                                else torch.zeros_like(role_bins))
                role_binding = role_bins * mesh_support
                role_binding_norm = role_binding.norm()
                # Preserve native ordinary FP32 order exactly. A finite
                # supplied role amplitude can nevertheless overflow FP32
                # product/norm and erase or NaN the normalized direction.
                # Recompute only this exceptional 256-coordinate reduction
                # in FP64; there is no new representation or normal-path math.
                if not bool(torch.isfinite(role_binding_norm)):
                    widened = role_bins.double() * mesh_support.double()
                    wide_norm = widened.norm()
                    if not bool(torch.isfinite(wide_norm)):
                        raise ValueError("Nonfinite role binding carrier")
                    role_binding = ((widened / wide_norm).to(features)
                                    if bool(wide_norm > 1e-6) else torch.zeros_like(role_binding))
                elif bool(role_binding_norm > 1e-6):
                    role_binding = role_binding / role_binding_norm
                else:
                    role_binding = torch.zeros_like(role_binding)
                # These context blocks are shared by role-swapped prompts. Give
                # the Mesh-mediated role binding room in the same decoder input.
                features[0:128] *= 0.25
                features[128:384] = role_binding
            # Keep a nonempty population event on the same unit scale as the
            # afferent/history/binding blocks. A truly empty or sub-epsilon
            # population remains untouched, so normalization cannot amplify
            # a numerical residue into an artificial event.
            population = features[384:512]
            population_norm = population.norm()
            if bool(population_norm > 1e-6):
                features[384:512] = population / population_norm
            if mode == "shuffled":
                features = features.index_select(0, self.shuffle_indices.to(features.device))
        self.last_feature_norm = float(features.norm().item())
        return features

    def _event_code(self, field, onset, rates):
        # No prompt vector, previous token ID, label or position enters W.
        # The previous code belongs to the branch and is already snapshotted
        # by SLL. predict() commits it once, after this function returns.
        u = F.normalize(field.sum(dim=(0, 1)), dim=0)
        if onset and (self.architecture_id == self.ALIGNED_PRODUCT or
                      (self.uses_partner_trace and self.architecture_id!=self.SCENE)):
            from .role_product import transport
            u = transport(u, getattr(self, "event_correction", None))
        if self.trace_control == "rotate-ff":
            u = u.roll(1)
        if not u.count_nonzero():
            # A true event may have zero signed afferent sum. Preserve post
            # evidence, without advancing or reviving an earlier trace.
            prior = torch.zeros_like(u)
        elif onset or self.trace_control == "no-history":
            prior = torch.zeros_like(u)
        else:
            prior = self.last_features[64:128].to(u)
        history = F.normalize(u + prior.roll(1), dim=0)
        # Share the existing E basis across population groups. Summing
        # independent groups of rows retains the original initialization
        # variance 1/128. For the compact profile this is simply E.
        basis = self.mesh_vector_encoder.reshape(-1, 128, self.mesh_vector_dim).sum(0)
        binding = F.normalize((torch.cat((u, prior)) @ basis).square(), dim=0)
        # Keep the physical amplitude. Normalizing a weak population
        # independently can amplify sparse state changes into large votes.
        from ziwago.research.cam_temporal_compression import temporal_projection_if_scoped
        population = temporal_projection_if_scoped(self,self.last_mesh_vector_bins.mean(0),'population')
        if population is None:
            population = self.last_mesh_vector_bins.mean(0) @ self.temporal_encoder
        if self.trace_control == "no-post":
            population = torch.zeros_like(population)
            rates = torch.zeros_like(rates)
        return torch.cat((u, history, binding, population, rates))

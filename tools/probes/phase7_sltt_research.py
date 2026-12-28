"""Detached PR19 Phase7 SLTT surrogate experiment. NOT native replay or accepted weights.

This intentionally preserves the branch's surrogate forward for matched optimizer
experiments, not the current organism's chemistry, temporal bins or loss.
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
        if competition_mode != "wta":
            raise ValueError(f"Unknown competition_mode: {competition_mode!r}")
        if integration_mode != "max":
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
        if (mesh.zone_targets.dtype != torch.long or mesh.recurrent_targets.dtype != torch.long
                or zw.shape != mesh.zone_targets.shape or rw.shape != mesh.recurrent_targets.shape
                or zw.shape != (self.n_zones,self.n_population,self.k) or rw.shape != (self.n_population,self.k)
                or not torch.isfinite(zw).all() or not torch.isfinite(rw).all() or (zw<0).any() or (rw<0).any()
                or (mesh.zone_targets<0).any() or (mesh.zone_targets>=self.n_population).any()
                or (mesh.recurrent_targets<0).any() or (mesh.recurrent_targets>=self.n_population).any()):
            raise ValueError("Invalid native map for detached surrogate")
        if loop.d_features != 516:
            raise ValueError("Detached PR19 surrogate requires the experimental 516D SLL layout")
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
        if (t_len < 1 or batch < 1 or zone_weights_seq.shape != (t_len,self.n_zones)
                or targets.shape != (t_len,batch) or targets.dtype != torch.long
                or targets.device != spikes_seq.device or zone_weights_seq.device != spikes_seq.device
                or not torch.isfinite(spikes_seq).all() or not torch.isfinite(zone_weights_seq).all()
                or (spikes_seq < 0).any() or (zone_weights_seq < 0).any()
                or (targets < 0).any() or (targets >= self.projector.shape[1]).any()):
            raise ValueError("Invalid detached supervised sequence")
        for controls in (ach_seq,pe_seq):
            if controls is not None and (len(controls)!=t_len or not all(math.isfinite(x) for x in controls)):
                raise ValueError("Invalid per-tick controls")
        state = spikes_seq.new_zeros((batch, self.n_population))
        per_tick: list[float] = []
        for t in range(t_len):
            ach_t = 0.5 if ach_seq is None else float(ach_seq[t])
            pe_t = 0.0 if pe_seq is None else float(pe_seq[t])
            logits, state = self.step_sltt(spikes_seq[t], zone_weights_seq[t], state, ach=ach_t, pe_mean=pe_t)
            per_tick.append(float(F.cross_entropy(logits, targets[t]).item()))
        return {"losses": per_tick, "loss_mean": sum(per_tick) / max(1, len(per_tick))}

    def fit_sequence_sltt(self, spikes_seq: torch.Tensor, zone_weights_seq: torch.Tensor,
                          targets: torch.Tensor, *, lr: float,
                          epochs: int, accumulate_ticks: bool,
                          ach_seq: tuple[float, ...] | list[float] | None = None,
                          pe_seq: tuple[float, ...] | list[float] | None = None) -> dict[str, object]:
        """Optimize ``[T, Z, B, P]`` sequence with O(1) temporal backward memory.

        ``accumulate_ticks=True`` (explicit experimental arm)
        accumulates ``(loss / T).backward()`` across all ticks before a single
        AdamW step per epoch, eliminating target-transition overshoot (8.6-11.7
        spikes seen with per-tick online stepping at lr=0.05).
        """
        if spikes_seq.ndim != 4 or spikes_seq.shape[1] != self.n_zones or spikes_seq.shape[3] != self.n_population:
            raise ValueError("Expected spikes_seq shape [T, Z, B, P]")
        if type(accumulate_ticks) is not bool:
            raise ValueError("Explicit accumulate_ticks bool required")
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
            "optimizer_updates": epochs if accumulate_ticks else t_len*epochs,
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


def pack_native_frames(frames, targets):
    """Strict contiguous actual frame capture, explicit class indices; no chemistry invention."""
    from ziwago.cortex.moe_cortex import ZoneEventFrame, MeshChemicalSnapshot
    if not frames or type(targets) is not torch.Tensor or targets.dtype != torch.long or targets.device.type!='cpu':
        raise ValueError("Native frames and exact integer class indices required")
    ticks=[];spikes=[];gates=[];ach=[];pe=[];native=[]
    for frame in frames:
        if type(frame) is not ZoneEventFrame or type(frame.tick_id) is not int or frame.tick_id<0 or (ticks and frame.tick_id!=ticks[-1]+1):
            raise ValueError("Require exact contiguous native frame ticks")
        chem=frame.chemistry
        if type(chem) is not MeshChemicalSnapshot or type(chem.tick_id) is not int or chem.tick_id!=frame.tick_id or "ach" not in chem.global_state:
            raise ValueError("Missing tick-matched chemistry ACh receipt")
        x=frame.spikes_by_zone; w=frame.zone_weights; z=frame.prediction_error_by_zone; a=frame.mesh_activity
        if (not all(type(t) is torch.Tensor and t.device.type=='cpu' and t.dtype==torch.float32 and torch.isfinite(t).all() for t in (x,w,z,a))
                or x.ndim!=3 or w.shape!=(x.shape[0],) or z.shape!=w.shape or a.shape!=x.shape[1:]
                or (x<0).any() or (w<0).any() or (z<0).any() or (z>1).any()
                or (ticks and x.shape!=spikes[0].shape) or not math.isfinite(float(chem.global_state['ach']))):
            raise ValueError("Invalid exact native frame payload")
        ids=frame.active_zone_ids
        if (type(ids) is not tuple or any(type(i) is not int or not 0<=i<x.shape[0] for i in ids)
                or len(set(ids))!=len(ids) or any(bool(x[i].count_nonzero()) for i in range(x.shape[0]) if i not in ids)):
            raise ValueError("Invalid active-zone receipt or unobserved spikes")
        ticks.append(frame.tick_id);spikes.append(x.clone());gates.append(w.clone());native.append(a.clone())
        ach.append(float(chem.global_state['ach']));pe.append(float(z.abs().mean()))
    x=torch.stack(spikes);w=torch.stack(gates)
    if targets.shape!=(len(ticks),x.shape[2]):raise ValueError("Explicit target shape mismatch")
    return dict(spikes_seq=x,zone_weights_seq=w,targets=targets.clone(),ach_seq=tuple(ach),pe_seq=tuple(pe),tick_ids=tuple(ticks),native_activity=torch.stack(native))


def native_window_evaluation(seed, candidate=None):
    """Disposable frozen owner, actual native temporal-window logits/CE.

    This is a fixed controlled training-input diagnostic, not held-out or
    language quality. No candidate is installed on the capture/live owner.
    """
    from nightlab_native_fixtures import fixture
    from ziwago.cortex.spiking_language import SpikingLanguageLoop
    from ziwago.organism.trainer_handoff import data_sha256
    c=fixture(seed,capacitance=.1,ff_strength=2.,dwell=3)
    try:
        l=SpikingLanguageLoop(c.moe_cortex,seed=seed+1);c.spiking_language_loop=l;l.ensure_tokens(list(range(32)));l.learning_enabled=False
        initial=data_sha256(c.export_runtime_state())
        if candidate is not None:
            with torch.no_grad():
                c.moe_cortex.synaptic_mesh.zone_connection_weights.copy_(candidate['mesh']['zone_connection_weights'])
                c.moe_cortex.synaptic_mesh.recurrent_connection_weights.copy_(candidate['mesh']['recurrent_connection_weights'])
                l.w_projector.copy_(candidate['decoder_sll']['w_projector'])
        losses=[];events=[];scores_hash=[]
        for i in range(8):
            x=torch.ones(64)*.1;x[i%2*32:(i%2+1)*32]=.2
            out=c.life.present(c,x,plastic_override=False,hippocampal_learning_override=False,route_lock_ids=[0,1]);out.language_onset=True
            scores=l.predict(out,l.token_ids);event=bool(l.last_spike_nonzero);events.append(event);scores_hash.append(data_sha256(scores))
            losses.append(float(F.cross_entropy(scores.reshape(1,-1),torch.tensor([i%2]))) if event else None)
        observed=[v for v in losses if v is not None]
        return dict(initial_sha256=initial,losses=losses,events=events,eventful_mean=sum(observed)/len(observed) if observed else None,scores_sha256=scores_hash)
    finally:c.close()

def run_native(seed=29):
    from nightlab_native_fixtures import fixture
    from ziwago.cortex.spiking_language import SpikingLanguageLoop
    from ziwago.organism.trainer_handoff import data_sha256
    from copy import deepcopy
    import time
    c=fixture(seed,capacitance=.1,ff_strength=2.,dwell=3)
    try:
        l=SpikingLanguageLoop(c.moe_cortex,seed=seed+1);c.spiking_language_loop=l;l.ensure_tokens(list(range(32)));l.learning_enabled=False
        initial=SLTTFullMeshTrainer(c.moe_cortex.synaptic_mesh,l)
        frames=[];labels=[]
        for i in range(8):
            # Actual physical present, two controlled different sensory inputs.
            # Class label is experimental, not language ground truth.
            x=torch.ones(64)*.1
            x[i%2*32:(i%2+1)*32]=.2
            out=c.life.present(c,x,plastic_override=False,hippocampal_learning_override=False,route_lock_ids=[0,1])
            frames.extend(out.zone_event_frames);labels.extend([[i%2]]*len(out.zone_event_frames))
        packed=pack_native_frames(frames,torch.tensor(labels,dtype=torch.long))
        anchor=data_sha256(c.export_runtime_state());args={k:packed[k] for k in ('spikes_seq','zone_weights_seq','targets','ach_seq','pe_seq')}
        with torch.no_grad():
            state=packed['spikes_seq'].new_zeros((1,initial.n_population));diff=[]
            for i in range(len(frames)):
                _,state=initial.step_sltt(packed['spikes_seq'][i],packed['zone_weights_seq'][i],state,ach=packed['ach_seq'][i],pe_mean=packed['pe_seq'][i])
                diff.append(float((state-packed['native_activity'][i]).abs().max()))
        results=[]
        native_baseline=native_window_evaluation(seed)
        for lr in (.01,.05):
            for accumulate in (False,True):
                model=deepcopy(initial);start=time.perf_counter();metrics=model.fit_sequence_sltt(**args,lr=lr,epochs=4,accumulate_ticks=accumulate)
                candidate=model.export_candidates()
                metrics.update(lr=lr,elapsed_s=time.perf_counter()-start,status='NOT_ACCEPTED',candidate_sha256=data_sha256(candidate))
                metrics['native_disposable']=native_window_evaluation(seed,candidate)
                assert metrics['native_disposable']['initial_sha256']==native_baseline['initial_sha256']
                results.append(metrics)
                assert data_sha256(c.export_runtime_state())==anchor
        return dict(seed=seed,ticks=packed['tick_ids'],events=int(torch.count_nonzero(packed['spikes_seq'])),capture_sha256=data_sha256(packed),surrogate_native_max_abs=max(diff),native_baseline=native_baseline,results=results)
    finally:c.close()


if __name__=='__main__':
    import json,resource
    torch.set_num_threads(1)
    print(json.dumps(dict(rows=[run_native(seed) for seed in (17,29,53)],maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))

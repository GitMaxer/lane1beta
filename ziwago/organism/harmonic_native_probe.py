"""Opt-in Flat/Cortex/Mesh/SLL seam for HMT-3; no production activation.

Use on an exclusively paused disposable core. Full runtime hashing and strict
evaluation rollback are intentionally expensive; this is a bounded diagnostic,
not a new per-token execution path. No labels enter the physical rollouts.
"""
from __future__ import annotations

import numpy as np
import torch

from ziwago.core import native_causal_resonance as h
from ziwago.cortex.spiking_language import without_prediction_credit
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.organism.trainer_handoff import _runtime_digests


def _numpy(t):
    if (not isinstance(t,torch.Tensor) or t.layout!=torch.strided
            or t.dtype==torch.bool or t.is_complex()):
        raise ValueError("native dense numeric tensor required")
    # Own bytes across physical ticks and rollback; never keep live aliases.
    v=t.detach().cpu().contiguous().numpy().copy()
    if not np.isfinite(v).all():
        raise ValueError("nonfinite native evidence")
    return v


def capture_receiver(core, geometry, *, owner_id, module_to_zone):
    """Use precisely the recipient's existing compositional SDR projection."""
    zones=tuple(h.a._int(z,"mapped zone") for z in module_to_zone)
    encoder=core.vsa_encoder
    if (encoder.n_modules!=h.M or encoder.bins_per_module!=h.N
            or encoder.active_per_module!=h.a.K or encoder.d_out!=h.DIM
            or core.moe_cortex.n_in!=h.DIM
            or any(z>=core.moe_cortex.n_columns for z in zones)):
        raise ValueError("recipient does not have the canonical HMT SDR/input geometry")
    return h.build_receiver(geometry,_numpy(encoder.w_proj),owner=owner_id,zones=zones)


def capture_frame(frame):
    """Require actual final source, not a legacy pre-recurrence winner fallback."""
    chem=frame.chemistry
    if chem is None or chem.tick_id!=frame.tick_id:
        raise ValueError("missing or stale native Mesh chemical snapshot")
    spikes=_numpy(frame.spikes_by_zone)
    gate=_numpy(frame.zone_weights)
    tag=_numpy(frame.mesh_final_source)
    activity=_numpy(frame.mesh_activity)
    pools=_numpy(chem.zone_state)
    router=_numpy(frame.router_input)
    if (spikes.ndim!=3 or spikes.shape[1]!=1 or
            gate.shape!=(spikes.shape[0],) or pools.shape!=(spikes.shape[0],3)
            or tag.ndim!=2 or tag.shape[0]!=1 or activity.shape!=tag.shape
            or router.shape!=(1,h.DIM)):
        raise ValueError("expected complete batch-one native event frame")
    chemical_sha=h._digest(chem.phase,chem.global_state,pools,chem.reference_state,
                           chem.mesh_phasic_da_enabled)
    observed_sha=h._digest(spikes,gate,tag,activity,router,chemical_sha)
    return h.EventFrame(frame.tick_id,frame.active_zone_ids,
                        np.count_nonzero(spikes,axis=(1,2)),tag[0],activity[0],
                        chem.phase,chemical_sha,observed_sha)


def _rollback_anchor(core):
    c=capture_native_checkpoint(core)
    return c.tick,c.state["runtime_sha256"]


def realize_inputs(cue,action,relative):
    """Own and preflight all four actual FP32 cue arms; no organism writes."""
    base=cue.detach().clone()
    base_array=_numpy(base)
    if np.linalg.norm(action.native_delta)>relative*np.linalg.norm(base_array.astype(np.float64)):
        raise ValueError("intervention exceeds relative cue norm budget")
    delta=torch.from_numpy(action.native_delta.copy()).to(base)
    inputs=(base,base.clone(),base+delta,base-delta)
    # Reject erased/nonrepresentable perturbations before entering the core.
    tolerance=max(h.EPS,1e-4*float(np.linalg.norm(action.native_delta)))
    for i,sign in ((2,1.),(3,-1.)):
        if np.linalg.norm(_numpy(inputs[i]).astype(np.float64)-base_array
                          -sign*action.native_delta)>tolerance:
            raise ValueError("device precision cannot realize the proposed intervention")
    return inputs


def physical_decision(core,loop,life,sent,vocab,tick,duration,language_onset):
    """One real fixed-dwell no-credit decision from the current owner boundary."""
    def cortical_step(x):
        # Full configured window, no target/dwell signal, no retries,
        # no route override or first-event early exit.
        out=life.present(core,x,plastic_override=False,
            hippocampal_learning_override=False,dwell_refractory_continuation=False,
            capture_refractory_dwell=False,stop_on_zonal_event=False,
            token_event_at_start=True)
        if getattr(loop,"requires_language_onset",False):
            out.language_onset=language_onset
        return out
    with without_prediction_credit(loop):
        scores,out=loop.step(sent.clone(),vocab,learn=False,cortical_step=cortical_step)
    if (core.chemistry.tick!=tick+duration or tuple(loop.token_ids)!=vocab
            or len(out.zone_event_frames)!=duration):
        raise RuntimeError("native horizon/vocabulary diverged")
    frames=tuple(capture_frame(f) for f in out.zone_event_frames)
    if tuple(f.tick for f in frames)!=tuple(range(tick+1,tick+duration+1)):
        raise RuntimeError("native physical receipts are not consecutive")
    score_array=_numpy(scores)
    return score_array,frames


def run_probe(core, receiver, action, cue, *, disposable=False,
              max_ticks=16, max_relative_norm=.1, language_onset=False):
    """Four actual fixed-duration native decisions from an exact state anchor.

    The caller supplies the native post-temporal-codec language input, NOT raw
    token IDs or HMT coordinates. This isolates the pre-physiology input seam;
    it is not an end-to-end text/generation probe. Each arm uses actual
    IntegratedOrganism.present -> MoECortex/Mesh -> SpikingLanguageLoop.step.
    The target is deliberately absent. All outputs are detached owned bytes.
    """
    if disposable is not True:
        raise ValueError("explicit exclusively paused disposable recipient required")
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
    if not isinstance(core,ZiwagoPureSynapticDialogueOrganismV14):
        raise TypeError("actual Flat organism required, no stand-in")
    if type(language_onset) is not bool:
        raise ValueError("explicit boolean language onset")
    if any(callable(v) for k,v in vars(core).items() if k.startswith("external_")):
        raise ValueError("external callbacks cannot be rolled back")
    h.validate_action(receiver,action)
    current=capture_receiver(core,receiver.geometry,owner_id=receiver.owner,
                             module_to_zone=receiver.zones)
    if current.identity!=receiver.identity:
        raise ValueError("projection/recipient geometry changed")
    cap=h.a._int(max_ticks,"maximum physical ticks per arm",1)
    relative=h.a._real(max_relative_norm,"relative cue norm cap",h.EPS,1.)
    loop=core.spiking_language_loop
    life=core._require_life()
    if loop.mode!="normal" or core.chemistry.phase!="awake":
        raise ValueError("normal awake native decision required")
    duration=h.a._int(life.cfg.ticks_per_token,"fixed native window",1)
    if duration>cap:
        raise ValueError("native window exceeds probe budget")
    vocab=tuple(loop.token_ids)
    if len(vocab)<2 or len(set(vocab))!=len(vocab):
        raise ValueError("registered full ordered decoder vocabulary required")
    if (not isinstance(cue,torch.Tensor) or cue.layout!=torch.strided
            or cue.dtype!=torch.float32 or tuple(cue.shape)!=(h.DIM,)
            or cue.device!=core.moe_cortex.w_router.device):
        raise ValueError("expected actual float32 native 64D input on cortex device")
    inputs=realize_inputs(cue,action,relative)
    tick,anchor=_rollback_anchor(core)
    if tick!=action.source_tick:
        raise ValueError("action must belong to current physical boundary")
    arms=[]
    for sent in inputs:
        if _rollback_anchor(core)!=(tick,anchor):
            raise RuntimeError("native recipient diverged before arm")
        with core.evaluation_context(strict_content=True):
            # The public handoff adapter forbids evaluation depth. Use its
            # canonical digest primitive only inside our exclusive transaction.
            start,_,_=_runtime_digests(core)
            score_array,frames=physical_decision(core,loop,life,sent,vocab,tick,duration,language_onset)
            end,_,_=_runtime_digests(core)
        # Reacquire references after rollback. Never assume stale tensor owners.
        restored_tick,restored=_rollback_anchor(core)
        if (restored_tick,restored)!=(tick,anchor):
            raise RuntimeError("strict native rollback fingerprint mismatch")
        arms.append(h.Arm(start,end,restored,_numpy(sent),vocab,score_array,frames))
        loop=core.spiking_language_loop
        life=core._require_life()
    return h.Probe("native",receiver.identity,action.identity,anchor,tick,*arms)

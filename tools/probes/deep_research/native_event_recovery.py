"""Research V628: read-only native idle and observed membrane substitutions."""
from __future__ import annotations
from contextlib import contextmanager
import torch
from ziwago.organism.trainer_handoff import data_sha256

GROUPS={"refractory":("refr",),"voltage":("v_s","v_d","v_a"),
        "voltage_and_refractory":("v_s","v_d","v_a","refr")}

def capture_membrane(core):
    out={}
    for i,c in enumerate(core.moe_cortex.columns):
        for name in GROUPS["voltage_and_refractory"]:
            v=getattr(c.pyr,name)
            if not isinstance(v,torch.Tensor) or not bool(torch.isfinite(v).all()):raise ValueError("invalid observed membrane field")
            out[(i,name)]=v.detach().clone()
    return out

@contextmanager
def substitute_membrane(core,before,group):
    """Research only: prior actual local voltage/refractory fields, no clock."""
    if group not in GROUPS:raise ValueError("unknown bounded membrane intervention")
    names=GROUPS[group];saved={}
    try:
        # Validate all geometry before any mutation.
        for i,c in enumerate(core.moe_cortex.columns):
            for name in names:
                v=getattr(c.pyr,name);ref=before[(i,name)]
                if v.shape!=ref.shape or v.dtype!=ref.dtype or v.device!=ref.device or not bool(torch.isfinite(ref).all()):
                    raise ValueError("membrane source geometry mismatch")
                saved[(i,name)]=v.detach().clone()
        with torch.no_grad():
            for (i,name) in saved:getattr(core.moe_cortex.columns[i].pyr,name).copy_(before[(i,name)])
        yield
    finally:
        with torch.no_grad():
            for (i,name),v in saved.items():getattr(core.moe_cortex.columns[i].pyr,name).copy_(v)

def weight_pins(core):
    """Named synaptic matrices, router and native SLL projector (not all runtime state)."""
    cort=core.moe_cortex
    rows=[]
    for i,c in enumerate(cort.columns):
        for name in ("w_ff","w_fb","w_rec"):
            syn=getattr(c,name)
            rows.extend((i,name,k,getattr(syn,k)) for k in ("w_slow","w_fast","mask"))
        rows.extend((i,name,getattr(c,name)) for name in ("w_pv","w_pv_in","w_sst_in","w_vip_in"))
    return dict(projector=data_sha256(core.spiking_language_loop.w_projector),
                mesh_named_synapses=data_sha256(rows),router=data_sha256(cort.w_router))

def physiology_receipt(core):
    chem=core.chemistry;life=core.life
    bundle=chem.bundle()
    cols=[]
    for i,c in enumerate(core.moe_cortex.columns):
        p=c.pyr
        cols.append(dict(column=i,voltage_mean=float(p.v_s.double().mean()),voltage_max=float(p.v_s.max()),
                         refractory_fraction=float((p.refr>0).float().mean()),threshold_mean=float(p.theta.double().mean()),
                         energy_mean=float(p.energy.double().mean()),ado_mean=float(p.ado_i.double().mean()),
                         down_fraction=float(p.down_phase_mask.float().mean()),met_gain=float(p.met_gain)))
    return dict(tick=int(chem.tick),clock=int(core.moe_cortex.global_clock_tick),bundle=bundle,
                process_s=float(chem.process_s),phase_elapsed_ms=float(chem.phase_elapsed_ms),
                last_spike_total=float(life._last_spike_total),relay_norm=float(life.last_relay_norm),
                broadcast_norm=float(life.last_broadcast_norm),criticality_gain=float(life.criticality_gain),
                replay_pending=len(life.replay),reward_events=int(life.reward_events),columns=cols)

@torch.no_grad()
def idle_tick(core):
    if core.learning_enabled or core.life.learning_enabled or core.spiking_language_loop.learning_enabled:
        raise RuntimeError("idle recovery requires closed learning")
    before=int(core.chemistry.tick)
    x=torch.zeros(core.moe_cortex.n_in,device=core.moe_cortex.w_router.device,dtype=core.moe_cortex.w_router.dtype)
    out=core.life.tick(core,x,hippocampal_learning_override=False,token_event=False)
    after=int(core.chemistry.tick)
    if after!=before+1 or core.moe_cortex.global_clock_tick!=after:raise RuntimeError("idle physical tick/clock mismatch")
    stats=physiology_receipt(core)
    stats["observed_zone_spike_count"]=float(out.zone_spikes.sum())
    stats["actual_idle_tick"]=True
    return stats

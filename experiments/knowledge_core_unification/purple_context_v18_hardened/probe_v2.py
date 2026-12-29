"""P18 v2 bounded read-only diagnostic; original P18 source/receipts unchanged.

A diagnostic observer, not native generation or learning policy.
Caller owns strict evaluation rollback and exact source/version qualification.
"""
from __future__ import annotations
import contextlib,copy,hashlib
from pathlib import Path
from dataclasses import fields
import torch
from ziwago.cortex.moe_cortex import ZoneEventFrame,MeshChemicalSnapshot
import ziwago.cortex.moe_cortex as _moe
from ziwago.organism.trainer_handoff import data_sha256

PROVENANCE={
    "p18_commit":"33f84bb489c1e6318e7bed018c9db2fba80b7736",
    "p18_probe_sha256":"db8f8b6a674aa85a33e87f4fde17752ee8e2255561576f2b4ad2322cb6167588",
    "native_flat_sha256":"65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30",
    "native_moe_sha256":"e9be382b084c3362a0b91b920e80ef766a634adf9f653e3f12063db665a2c7d9",
    "native_sll_sha256":"42141f028a6162d6c3c6462a75073b1baee37d12156218cbfd930f5626614ba8",
    "native_trainer_handoff_sha256":"feb39e6d0ee32e9f0673c43e9325b209ab4a34b922a1ad6cdc76751f868dbc5d",
    "native_delivery_sha256":"7367effd57c4417017c0dc4f34e6766a0e19f264d4a32c8f7a45cd95b0ad0bbd",
}
SUBSET="router_mesh_spikes_v2"
DECLARED="all_declared_zone_event_frame_fields_v2"
SUBSET_FIELDS=("tick_id","router_input","mesh_activity","spikes_by_zone")
FRAME_FIELDS=("tick_id","active_zone_ids","zone_weights","spikes_by_zone","chemistry",
 "prediction_error_by_zone","mesh_ne_surprise_gain","mesh_activity","mesh_winner_zones",
 "mesh_final_source","recurrent_telemetry","mesh_zonal_eligibility","mesh_recurrent_eligibility",
 "refractory_dwell_by_zone","zone_afferents","cell_contacts","cell_source_mass",
 "voltage_rows","router_input")
CHEM_FIELDS=("tick_id","phase","global_state","zone_state","reference_state","mesh_phasic_da_enabled")
SCOPES=(SUBSET,DECLARED)
MODES=("stock","first_only","cap1")

def require(ok,why):
    if not ok:raise ValueError(why)

def assert_native_source():
    root=Path(_moe.__file__).resolve().parents[1]
    for path,key in (
        ("organism/flat.py","native_flat_sha256"),("cortex/moe_cortex.py","native_moe_sha256"),
        ("cortex/spiking_language.py","native_sll_sha256"),
        ("organism/trainer_handoff.py","native_trainer_handoff_sha256"),
        ("cortex/afferent_delivery.py","native_delivery_sha256"),
    ):
        require(hashlib.sha256((root/path).read_bytes()).hexdigest()==PROVENANCE[key],
                "unqualified native P18 source: "+path)

def frozen(extra_windows,cortical_learning,hippocampal_learning,expected):
    require(type(extra_windows) is int and extra_windows==expected
            and cortical_learning is False and hippocampal_learning is False,
            "diagnostic requires exact recovery cap and both learning controls False")


def source_event(core,frames):
    """Match stock native Optional[Tensor] mask handling and report coverage."""
    mesh=[f for f in frames if getattr(f,"mesh_activity",None) is not None]
    masks=[core.spiking_language_loop._final_zonal_source_mask(f) for f in mesh]
    observed=[m for m in masks if isinstance(m,torch.Tensor)]
    return dict(event=any(bool(m.any()) for m in observed),
                mesh_frames=len(mesh),source_masks=len(observed))

def positive_first_only(core,x,*,concepts,cortical_learning,hippocampal_learning,
                        dwell_value_signal,min_dwell,extra_windows):
    frozen(extra_windows,cortical_learning,hippocampal_learning,1)
    assert_native_source()
    life=core._require_life()
    full=getattr(life.cfg,"language_full_window",False)
    options=dict(concepts=concepts,plastic_override=cortical_learning,
                 hippocampal_learning_override=hippocampal_learning,
                 dwell_value_signal=dwell_value_signal,
                 dwell_min_ticks=int(life.cfg.ticks_per_token) if full else min_dwell)
    if full and getattr(core.spiking_language_loop,"stop_on_zonal_event",False):
        options["stop_on_zonal_event"]=True
    # Native recovery_window(attempt=0) is nullcontext on the pinned source.
    result=life.present(core,x,**options,token_event_at_start=True,dwell_refractory_continuation=False)
    frames=tuple(getattr(result,"zone_event_frames",()))
    observed=source_event(core,frames)
    out=copy.copy(result)
    out.dwell_telemetry=dict(getattr(result,"dwell_telemetry",None) or {},
        recovery_windows=[dict(window=0,actual_ticks=len(frames),final_zonal_event=observed["event"])],
        recovery_extra_windows_used=0,recovery_total_ticks=len(frames))
    return out

def declared_payload(frame):
    # Only the exact pinned dataclass inventories. No arbitrary object traversal,
    # no generic loader, no deepcopy. Unsupported field value types fail closed
    # in the existing data-only digest function. Does not cover owner-wide state.
    require(type(frame) is ZoneEventFrame and tuple(f.name for f in fields(frame))==FRAME_FIELDS
            and set(vars(frame))==set(FRAME_FIELDS),"unqualified native frame schema")
    values=[]
    for name in FRAME_FIELDS:
        value=getattr(frame,name)
        if name=="chemistry" and value is not None:
            require(type(value) is MeshChemicalSnapshot
                    and tuple(f.name for f in fields(value))==CHEM_FIELDS
                    and set(vars(value))==set(CHEM_FIELDS),"unqualified native chemistry schema")
            value=tuple((k,getattr(value,k)) for k in CHEM_FIELDS)
        values.append((name,value))
    return tuple(values)

def frame_receipt(frame,scope):
    require(scope in SCOPES,"unknown frame evidence scope")
    # Same per-field ordered subset as actual P02/P18 native tick-read receipt.
    require(type(frame.tick_id) is int and frame.tick_id>0,"exact physical tick ID")
    subset=(frame.tick_id,data_sha256(frame.router_input),
            data_sha256(frame.mesh_activity),data_sha256(frame.spikes_by_zone))
    full=data_sha256(declared_payload(frame)) if scope==DECLARED else None
    return subset,full

@contextlib.contextmanager
def observe(core,mode,hook,*,scope=SUBSET):
    """Record actual present windows, one onset/token, <=2 tokens and cap1.
    
    Observer failure after present is fail-stop; caller must restore via the
    existing strict evaluation transaction. Hook restoration is unconditional.
    """
    require(mode in MODES and scope in SCOPES,"diagnostic mode/scope")
    assert_native_source()
    life=core._require_life();present=life.present;window=core._present_language_window
    require(type(life.cfg.ticks_per_token) is int and 1<=life.cfg.ticks_per_token<=16,
            "bounded token window")
    groups=[];physical=[];current=None
    def observed(*args,**kw):
        require(current is not None and len(current)<(2 if mode=="cap1" else 1),
                "presentation outside bounded diagnostic window")
        require(kw.get("plastic_override") is False
                and kw.get("hippocampal_learning_override") is False,
                "presentation requires both learning overrides False")
        if current:
            require(current[-1]["source_masks"]>0 and not current[-1]["event"],
                    "retry without observed silent source")
        before=int(core.chemistry.tick)
        out=present(*args,**kw)
        after=int(core.chemistry.tick)
        frames=tuple(getattr(out,"zone_event_frames",()))
        require(0<len(frames)<=16 and all(type(f.tick_id) is int for f in frames)
                and [f.tick_id for f in frames]==list(range(before+1,after+1)),
                "native physical frame chronology")
        evidence=source_event(core,frames)
        pairs=[frame_receipt(f,scope) for f in frames]
        subset=[s for s,_ in pairs];declared=[d for _,d in pairs] if scope==DECLARED else None
        record=dict(ticks=after-before,frames=subset,declared_frames=declared,
                    frame_scope=scope,**evidence,onset=kw.get("token_event_at_start",True),
                    stop=kw.get("stop_on_zonal_event",False),
                    refractory=kw.get("dwell_refractory_continuation",None))
        current.append(record);physical.extend(subset)
        return out
    def grouped(x,**kw):
        nonlocal current
        require(current is None and len(groups)<2,"nested or overbudget token window")
        frozen(kw.get("extra_windows"),kw.get("cortical_learning"),
               kw.get("hippocampal_learning"),0 if mode=="stock" else 1)
        current=[];groups.append(current)
        try:
            if mode=="first_only":return positive_first_only(core,x,**kw)
            return window(x,**kw)
        finally:current=None
    with hook(life,"present",observed),hook(core,"_present_language_window",grouped):
        yield groups,physical
    require(bool(groups) and all(1<=len(g)<=(2 if mode=="cap1" else 1) for g in groups),
            "incomplete observed window")
    require(all(g[0]["onset"] is True and all(w["onset"] is False for w in g[1:]) for g in groups),
            "one native onset per token")
    require(all(w["source_masks"]>0 and not w["event"] for g in groups for w in g[:-1]),
            "additional attempt lacks observed silence")

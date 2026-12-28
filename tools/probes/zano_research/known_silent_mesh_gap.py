"""Detached, explicitly declared constant-None chemistry Mesh silence experiment.

This is not a runtime adapter or receipt replay. The source Mesh is borrowed
read-only; only a detached copy runs the existing native integrate method.
No external event frames or learning credit are produced, and no commit API
exists. Caller-supplied zero inputs are an explicit declaration, not proof
that an unobserved historical interval was silent.
"""
from dataclasses import dataclass
import math
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh

DECLARATION = "explicit_zero_zonal_constant_none_one_step"
MAX_STEPS = 64
MAX_TENSOR_ELEMENTS = 1_000_000
_TENSORS = ("zone_targets", "zone_connection_weights", "eligibility",
            "recurrent_targets", "recurrent_connection_weights",
            "recurrent_eligibility", "population_state")
_SCALARS = ("n_zones", "n_population", "collect_telemetry", "connections_per_source",
            "learning_rate", "base_retention", "last_tick_id", "total_steps",
            "total_updates", "last_update_norm")
_FIELDS = frozenset((*_TENSORS, *_SCALARS, "last_telemetry"))


@dataclass(frozen=True)
class DeclaredSilentStep:
    tick_id: int
    spikes_by_zone: torch.Tensor
    zone_weights: torch.Tensor
    chemistry: object


@dataclass(frozen=True)
class DetachedSilentMeshStage:
    mesh: CorticalSynapticMesh  # disposable clone, never the source owner
    source_tick: int
    resume_tick: int
    executed_tick_ids: tuple[int, ...]
    declaration: str
    historical_observation: bool = False
    execution_permitted: bool = False  # no native owner application


def _tensor(t, shape, dtype, name, *, nonnegative=True):
    if (type(t) is not torch.Tensor or t.layout != torch.strided
            or t.device.type != "cpu" or t.dtype != dtype or not t.is_contiguous()
            or t.requires_grad or tuple(t.shape) != shape):
        raise ValueError(f"{name} requires detached contiguous native CPU tensor geometry")
    if (t.numel() > MAX_TENSOR_ELEMENTS or not bool(torch.isfinite(t).all())
            or (nonnegative and bool((t < 0).any()))):
        raise ValueError(f"{name} has inadmissible value or size")


def _validate_mesh(mesh):
    if type(mesh) is not CorticalSynapticMesh or set(vars(mesh)) != _FIELDS:
        raise ValueError("requires exact current standalone Mesh fields")
    z,n,k=mesh.n_zones,mesh.n_population,mesh.connections_per_source
    if (any(type(x) is not int or x < 1 for x in (z,n,k)) or k > n
            or type(mesh.collect_telemetry) is not bool
            or any(type(getattr(mesh,x)) not in (int,float)
                   or not math.isfinite(getattr(mesh,x)) for x in
                   ("learning_rate","base_retention","last_update_norm"))
            or any(type(getattr(mesh,x)) is not int or getattr(mesh,x)<0
                   for x in ("total_steps","total_updates"))
            or type(mesh.last_tick_id) is not int or mesh.last_tick_id < -1
            or (mesh.last_tick_id == -1) != (mesh.total_steps == 0)):
        raise ValueError("invalid standalone Mesh geometry or history")
    for targets,weights,eligibility,shape in (
        (mesh.zone_targets,mesh.zone_connection_weights,mesh.eligibility,(z,n,k)),
        (mesh.recurrent_targets,mesh.recurrent_connection_weights,mesh.recurrent_eligibility,(n,k))):
        _tensor(targets,shape,torch.long,"targets")
        _tensor(weights,shape,torch.float32,"weights")
        _tensor(eligibility,shape,torch.float32,"eligibility")
        if bool((targets>=n).any()) or bool((weights>1).any()) or bool((eligibility>8).any()):
            raise ValueError("invalid sparse Mesh state")
        if not bool(torch.isfinite(weights.sum(dim=-1)).all()):
            raise ValueError("nonfinite sparse row sum")
    p=mesh.population_state
    if type(p) is not torch.Tensor or p.ndim != 2 or p.shape[0] < 1:
        raise ValueError("invalid population batch")
    batch=int(p.shape[0]);_tensor(p,(batch,n),torch.float32,"population")
    if bool((p>2).any()) or sum(getattr(mesh,x).numel() for x in _TENSORS)>MAX_TENSOR_ELEMENTS:
        raise ValueError("population or aggregate budget")
    # Independent cloning must not change a caller-supplied tensor alias.
    storages={getattr(mesh,x).untyped_storage().data_ptr() for x in _TENSORS}
    if len(storages)!=len(_TENSORS):
        raise ValueError("unsupported aliased Mesh tensors")
    if (type(mesh.last_telemetry) is not dict
            or any(type(key) is not str or type(value) not in (int,float)
                   or not math.isfinite(value) for key,value in mesh.last_telemetry.items())):
        raise ValueError("unsupported Mesh telemetry")
    return z,n,batch


@torch.no_grad()
def stage_known_silent_mesh(mesh, *, expected_last_tick, resume_tick,
                            steps, declaration):
    """Stage exactly the supplied missing IDs; never infer or mutate history.

    An initial unobserved Mesh (last_tick=-1) permits an empty first-anchor
    request; there is no history to fill. Established adjacent resume must
    also pass an empty sequence. All other requests need every exact missing
    tick and explicit zero source tensors, weights and chemistry=None.
    Caller must provide stable exclusively read-borrowed source/inputs for the
    duration. No protection or contract for concurrent writers is claimed.
    """
    if type(declaration) is not str or declaration != DECLARATION:
        raise ValueError("explicit constant-None silence declaration required")
    z,n,batch=_validate_mesh(mesh)
    if (type(expected_last_tick) is not int or expected_last_tick != mesh.last_tick_id
            or type(resume_tick) is not int or resume_tick < 0
            or resume_tick <= expected_last_tick or type(steps) not in (tuple,list)):
        raise ValueError("source tick, resume tick or sequence invalid")
    count=0 if expected_last_tick==-1 else resume_tick-expected_last_tick-1
    if count>MAX_STEPS or len(steps)!=count or count*(z*batch*n+z)>MAX_TENSOR_ELEMENTS:
        raise ValueError("missing/incomplete/unbounded silent chronology")
    for i,step in enumerate(steps):
        if (type(step) is not DeclaredSilentStep or type(step.tick_id) is not int
                or step.tick_id!=expected_last_tick+i+1 or step.chemistry is not None):
            raise ValueError("missing, out-of-order or unknown-chemistry silent step")
        _tensor(step.spikes_by_zone,(z,batch,n),torch.float32,"silent spikes")
        _tensor(step.zone_weights,(z,),torch.float32,"zone weights")
        if bool(torch.count_nonzero(step.spikes_by_zone)):
            raise ValueError("declared silent step contains actual zonal event")
    # Deliberately only copy exact native fields into a new standalone object;
    # no generic runtime tree/checkpoint, constructor RNG, or live owner.
    clone=object.__new__(CorticalSynapticMesh)
    for name in _SCALARS:
        setattr(clone,name,getattr(mesh,name))
    for name in _TENSORS:
        setattr(clone,name,getattr(mesh,name).clone())
    clone.last_telemetry=dict(mesh.last_telemetry)
    for step in steps:
        clone.integrate(step.spikes_by_zone,step.zone_weights,chemistry=None,
                        tick_id=step.tick_id)
    return DetachedSilentMeshStage(clone,expected_last_tick,resume_tick,
                                  tuple(step.tick_id for step in steps),declaration)

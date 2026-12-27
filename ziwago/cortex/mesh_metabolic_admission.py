"""Experimental native zonal Mesh credit settlement (ZANO issue #17).

Explicit CPU reference: obtain a proposal from the *actual* Mesh writer on
a disposable copy, then bound accepted post-projection L1 per physical ATP
payer. No default trainer/clock hook. Recurrent population links have no
established zonal payer and are observed only, never committed here.
The common price is a dimensionless engineering hypothesis, not a measured
biochemical ATP model. The separate direct debit is NOT also added to load.
"""
from copy import deepcopy
from fractions import Fraction
import math
import torch

from .moe_cortex import CorticalSynapticMesh
from ..organism.physiology import OrganismPhysiology
from ..core.predictive_plasticity_budget import reserve


def _fraction(value):
    return Fraction(float(value))


def _l1(before, after):
    """Exact cost of represented CPU storage values, not the raw proposal."""
    a,b=before.reshape(-1).tolist(),after.reshape(-1).tolist()
    return sum((abs(_fraction(v)-_fraction(u)) for u,v in zip(a,b) if u!=v),Fraction(0))


def _validate_rows(before, after):
    if (before.shape!=after.shape or before.dtype!=after.dtype
            or before.device.type!="cpu" or after.device!=before.device
            or before.dtype not in (torch.float32,torch.float64)):
        raise ValueError("budgeted Mesh reference requires matching CPU weight tensors")
    for x in (before,after):
        if not bool((torch.isfinite(x)&(x>=0)&(x<=1)).all()):
            raise ValueError("invalid weight support")
        sums=x.sum(-1)
        active=x.gt(0.).any(-1)
        tolerance=8*torch.finfo(x.dtype).eps*max(1,x.shape[-1])
        if not bool((~active|((sums-1.).abs()<=tolerance)).all()):
            raise ValueError("budget requires normalized live rows")
    if not torch.equal(before>0.,after>0.):
        raise ValueError("budget cannot change structural support")


def _debit(energy, cost, dtype):
    """Stored ATP remainder rounded toward greater debit, never free credit."""
    if cost==0:
        return energy, Fraction(0)
    remaining=_fraction(energy)-cost
    if remaining<0:
        return None,None
    candidate=torch.tensor(float(remaining),dtype=dtype)
    if _fraction(candidate.item())>remaining:
        candidate=torch.nextafter(candidate,torch.zeros_like(candidate))
    value=candidate.item()
    return value,_fraction(energy)-_fraction(value)


def _fit_zone(before, projected, energy, limit, price, dtype):
    """Feasible convex shadow, not an edge-utility optimum.

    Native has already masked/clipped/rejected/normalized the proposal.
    Interpolate normalized storage endpoints; recompute exact stored L1
    and representable ATP settlement. Zero is always an admissible control.
    """
    full=price*_l1(before,projected)
    baseline=(before.clone(),0.,Fraction(0),energy,Fraction(0))
    if limit<=0 or full==0:
        return baseline
    upper=min(1.,float(limit/full))
    def attempt(scale):
        accepted=projected.clone() if scale==1. else torch.lerp(before,projected,scale)
        _validate_rows(before,accepted)
        cost=price*_l1(before,accepted)
        if cost>limit:
            return None
        remainder,debit=_debit(energy,cost,dtype)
        if remainder is None or debit>limit or debit<cost:
            return None
        return accepted,scale,cost,remainder,debit
    result=attempt(upper)
    if result is not None:
        return result
    # Finite search: keep a verified feasible candidate, never rely on the
    # monotonicity of floating-point rounding to authorize a final write.
    lo,hi=0.,upper
    best=baseline
    for _ in range(52):
        mid=(lo+hi)*.5
        if mid==lo or mid==hi:
            break
        result=attempt(mid)
        if result is None:
            hi=mid
        else:
            lo=mid;best=result
    return best


@torch.no_grad()
def admit_zonal_credit(mesh: CorticalSynapticMesh, physiology: OrganismPhysiology,
                       population_credit: torch.Tensor, *, expected_tick: int,
                       expected_updates: int, cost_per_unit: float,
                       prior_forecast=None, reserve_fraction: float=.5,
                       apply: bool=False, unbudgeted_control: bool=False, **learn_kwargs):
    """Stage or explicitly settle one native Mesh credit with its ATP owner.

    Shadow is the default and is state-neutral. Applying requires an exact
    owner clock + update counter, awake chemistry, the native energy gate,
    validated normalized CPU rows, and a distinct explicit price. The
    original native writer is used only on a disposable copy. Recurrent
    updates are reported as unpaid/withheld, never silently attributed.
    """
    if not isinstance(mesh,CorticalSynapticMesh) or not isinstance(physiology,OrganismPhysiology):
        raise ValueError("actual Mesh and physiology owners required")
    if (type(expected_tick) is not int or expected_tick<0
            or type(expected_updates) is not int or expected_updates<0
            or mesh.last_tick_id!=expected_tick or physiology.tick!=expected_tick
            or mesh.total_updates!=expected_updates):
        raise ValueError("stale credit receipt or owner clock mismatch")
    if type(apply) is not bool or type(unbudgeted_control) is not bool or (unbudgeted_control and not apply) or isinstance(cost_per_unit,bool) or isinstance(reserve_fraction,bool) or not math.isfinite(cost_per_unit) or cost_per_unit<=0 or not math.isfinite(reserve_fraction) or not 0<=reserve_fraction<=1:
        raise ValueError("invalid budget configuration")
    if mesh.n_zones!=physiology.n_zones:
        raise ValueError("zone payer geometry mismatch")
    physiology._validate_owned_state()
    pool=physiology._validated_fraction_pool("zone_atp")
    if (mesh.zone_connection_weights.device.type!="cpu"
            or mesh.recurrent_connection_weights.device.type!="cpu"
            or not torch.is_tensor(population_credit) or population_credit.device.type!="cpu"):
        raise ValueError("CPU shadow/reference only")
    if not math.isfinite(float(physiology.s.lactate)):
        raise ValueError("invalid ATP mirror")
    load=physiology.zone_load
    if (not torch.is_tensor(load) or load.device.type!="cpu" or load.shape!=pool.shape
            or not load.is_floating_point() or not bool((torch.isfinite(load)&(load>=0)).all())):
        raise ValueError("invalid prior load")
    # Explicit bounded normalization of the *observed* load. Forecast state
    # belongs to the caller, not a second hidden physiology reservoir.
    observed=(load/(1.+load)).tolist()
    prior=[0.]*mesh.n_zones if prior_forecast is None else list(prior_forecast)
    if len(prior)!=mesh.n_zones:
        raise ValueError("forecast geometry")
    forecast=[reserve(p,o) for p,o in zip(prior,observed)]
    available=pool.tolist()
    price=_fraction(cost_per_unit); fraction=_fraction(reserve_fraction)
    awake=physiology.phase=="awake" and physiology.f_mod()>0.

    before=mesh.zone_connection_weights.detach().clone()
    rec_before=mesh.recurrent_connection_weights.detach().clone()
    trial=deepcopy(mesh)
    projection={}
    if "projection_receipt" in learn_kwargs:
        raise ValueError("settlement owns its projection receipt")
    original_norm=trial.learn(population_credit,projection_receipt=projection,**learn_kwargs)
    writer_projected=trial.zone_connection_weights
    _validate_rows(before,writer_projected)
    _validate_rows(rec_before,trial.recurrent_connection_weights)
    # A rejected or untouched row must not acquire a new charge merely
    # because the legacy writer re-normalized the storage rounding.
    if projection:
        zonal=projection["zonal"]
        eligible=zonal["requested_nonzero"] & ~zonal["rejected_prune"]
        projected=torch.where(eligible.unsqueeze(-1),writer_projected,before)
    else:
        eligible=torch.zeros_like(before.sum(-1),dtype=torch.bool)
        projected=before.clone()

    accepted=before.clone(); next_pool=pool.detach().clone()
    rows=[]
    for q,energy in enumerate(available):
        limit=max(Fraction(0),_fraction(energy)-max(_fraction(physiology.cfg.theta_energy),fraction*_fraction(forecast[q])))
        if not awake or energy<=physiology.cfg.theta_energy:
            limit=Fraction(0)
        if unbudgeted_control and awake and energy>physiology.cfg.theta_energy:
            # Recurrence-matched sham: same zonal writer, no pricing/debit.
            # Do not silently use this as a settled credit path.
            row=projected[q].clone();scale=1. if _l1(before[q],row)>0 else 0.
            cost=debit=Fraction(0);remainder=energy
        else:
            row,scale,cost,remainder,debit=_fit_zone(before[q],projected[q],energy,limit,price,pool.dtype)
        accepted[q].copy_(row);next_pool[q]=remainder
        rows.append(dict(zone=q,atp_before=energy,forecast=forecast[q],budget=float(limit),
                         projected_l1=float(_l1(before[q],writer_projected[q])),
                         eligible_projected_l1=float(_l1(before[q],projected[q])),
                         eligible_rows=int(eligible[q].sum()),scale=scale,
                         accepted_l1=float(_l1(before[q],row)),cost=float(cost),
                         actual_debit=float(debit),atp_after=remainder))
    _validate_rows(before,accepted)
    if not bool((torch.isfinite(next_pool)&(next_pool>=0)&(next_pool<=pool)).all()):
        raise ValueError("invalid final ATP plan")
    applied_norm=float((accepted-before).norm())
    recurrent_l1=float(_l1(rec_before,trial.recurrent_connection_weights))
    receipt=dict(tick=expected_tick,updates_before=expected_updates,mode="shadow",
                 zones=rows,unassigned_recurrent_l1=recurrent_l1,
                 recurrent_committed=False,combined_writer_l2=original_norm,
                 accepted_zonal_l2=applied_norm,cost_per_unit=cost_per_unit,
                 settlement="separate ATP pool debit; not included in physical load")
    if not apply or not awake or trial.total_updates==expected_updates:
        return receipt
    # All checks first, then one synchronous explicit owner transaction.
    # Preserve native weight tensor identity and leave the load ledger intact.
    old_pool=physiology.zone_atp
    old_lactate=physiology.s.lactate
    old_norm=mesh.last_update_norm
    try:
        mesh.zone_connection_weights.copy_(accepted)
        physiology.zone_atp=next_pool
        physiology.s.lactate=float(next_pool.mean())
        mesh.total_updates=expected_updates+1
        mesh.last_update_norm=applied_norm
        physiology._validate_owned_state()
    except Exception:
        mesh.zone_connection_weights.copy_(before)
        physiology.zone_atp=old_pool;physiology.s.lactate=old_lactate
        mesh.total_updates=expected_updates;mesh.last_update_norm=old_norm
        raise
    receipt["mode"]="control" if unbudgeted_control else "accepted"
    if unbudgeted_control:
        receipt["settlement"]="matched zonal-only control; no ATP debit"
    receipt["updates_after"]=mesh.total_updates
    return receipt


def validate_training_scope(core):
    """Pilot admission: small CPU only, before initiating any training wave."""
    life=getattr(core,"life",None)
    if life is None:
        raise ValueError("ZANO credit requires an integrated physiology owner")
    life.cfg.validate_controls()
    if life.cfg.zano_mesh_credit_mode not in ("shadow","zonal_control","active"):
        raise ValueError("explicit ZANO pilot mode required")
    cortex=core.moe_cortex
    if (cortex.n_columns*cortex.neurons_per_column>4096
            or any(c.pyr.v_s.device.type!="cpu" for c in cortex.columns)
            or cortex.synaptic_mesh.zone_connection_weights.device.type!="cpu"
            or core.spiking_language_loop.w_projector.device.type!="cpu"):
        raise ValueError("ZANO token credit transaction is a small CPU pilot only")
    if getattr(core,"external_sleep_phase_fn",None) is not None:
        raise ValueError("ZANO pilot does not cover external sleep callbacks")


def learn_native_token(core,cortical_out,target_token,token_ids,*,task_modulation,modulators):
    """Actual Flat token-credit seam, explicit rollback of the full credit.

    The physical forward is already complete and has its single-use SLL
    receipt. Failure restores the pre-credit core/RNG, invalidates the
    transient forward receipt (never replay a stale version stamp), and
    requires a fresh forward before teaching again. No second decoder.
    """
    from .spiking_language import _PREDICTIONS
    from ..organism.trainer_handoff import data_sha256
    validate_training_scope(core)
    life=core.life
    loop=core.spiking_language_loop
    prediction=_PREDICTIONS.get(loop)
    if prediction is None or prediction[0] is not cortical_out:
        raise ValueError("ZANO token settlement requires its exact current prediction")
    frames=tuple(getattr(cortical_out,"zone_event_frames",()))
    ticks=tuple(getattr(f,"tick_id",None) for f in frames)
    if (not ticks or any(type(t) is not int or t<0 for t in ticks)
            or any(a>=b for a,b in zip(ticks,ticks[1:]))
            or ticks[-1]!=core.chemistry.tick
            or ticks[-1]!=core.moe_cortex.synaptic_mesh.last_tick_id):
        raise ValueError("ZANO token settlement requires current ordered native ticks")
    before=core.export_runtime_state()
    baseline_hash=data_sha256(before)
    mode=life.cfg.zano_mesh_credit_mode
    mesh=core.moe_cortex.synaptic_mesh
    expected_updates=mesh.total_updates
    called=False
    def receive(credit,*,credit_tick_ids,**kwargs):
        nonlocal called
        if called:
            raise ValueError("duplicate ZANO credit receiver call")
        if (not credit_tick_ids or any(t not in ticks for t in credit_tick_ids)
                or any(a>=b for a,b in zip(credit_tick_ids,credit_tick_ids[1:]))):
            raise ValueError("ZANO credit ticks contradict forward receipt")
        called=True
        receipt=admit_zonal_credit(mesh,core.chemistry,credit,
                    expected_tick=ticks[-1],expected_updates=expected_updates,
                    cost_per_unit=life.cfg.zano_mesh_credit_cost,
                    reserve_fraction=life.cfg.zano_mesh_credit_reserve,
                    prior_forecast=getattr(life,"_zano_credit_forecast",None),
                    apply=mode in ("active","zonal_control"),unbudgeted_control=mode=="zonal_control",**kwargs)
        receipt["requested_mode"]=mode
        receipt["forward_ticks"]=list(ticks)
        receipt["credit_ticks"]=list(credit_tick_ids)
        receipt["target_token_id"]=int(target_token)
        life._zano_credit_forecast=tuple(r["forecast"] for r in receipt["zones"])
        if mode=="shadow":
            # Calculate hypothetical settlement, then retain actual legacy
            # weight trajectory + physiology in the matched shadow control.
            norm=mesh.learn(credit,**kwargs)
            receipt["actual_zonal_debit"]=0.
            receipt["actual_legacy_combined_l2"]=float(norm)
        elif receipt["mode"] in ("accepted","control"):
            norm=receipt["accepted_zonal_l2"]
            receipt["actual_zonal_debit"]=sum(r["actual_debit"] for r in receipt["zones"])
        else:
            norm=0.
            receipt["actual_zonal_debit"]=0.
            receipt["mode"]="blocked_by_native_gate"
        return norm,receipt
    try:
        update=loop.learn(cortical_out,target_token,token_ids,
                          task_modulation=task_modulation,modulators=modulators,
                          mesh_credit_receiver=receive)
        if not called:
            update["zano_mesh_budget"]=dict(mode="not_applied",requested_mode=mode,
                reason=update.get("skip_reason","no_eligible_mesh_credit"),
                forward_ticks=list(ticks),credit_ticks=[],target_token_id=int(target_token),
                actual_zonal_debit=0.)
        return update
    except BaseException:
        _PREDICTIONS.pop(loop,None)
        cortical_out._credit_used=True
        core.load_runtime_state(before,remove_missing_attributes=True,_transactional=False)
        if data_sha256(core.export_runtime_state())!=baseline_hash:
            raise RuntimeError("ZANO token credit rollback did not reproduce exact core state")
        raise

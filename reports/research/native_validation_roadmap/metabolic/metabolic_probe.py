"""Detached ATP/ADO identifiability probe for native Physiology and Mesh.
Run from the pinned checkout root; no checkpoint, training, or runtime patch.
The held load and input amplitudes are declared experimental controls.
"""
from dataclasses import replace
import hashlib
import json
import math
import random
from pathlib import Path
import inspect
import subprocess

import torch

from ziwago.organism.physiology import OrganismPhysiology
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import (
    SparselyGatedCorticalMoE, export_runtime_tree, load_runtime_tree,
)


def require(condition, reason):
    if not bool(condition):
        raise AssertionError(reason)


def sha(obj):
    return data_sha256(obj)


def state_hash(owner):
    return sha(export_runtime_tree(owner))


def restore(owner, snapshot, expected):
    result = load_runtime_tree(owner, snapshot, _remove_missing_attributes=True)
    require(result is owner, "owner identity changed on restore")
    require(state_hash(owner) == expected, "owner restore was not exact")


def rates(p, effective_load, phase):
    cfg = p.physiology_cfg
    recovery = (cfg.sleep_recovery_multiplier if phase != "awake" else 1.) / cfg.atp_recovery_tau_ms
    clear = (cfg.sleep_ado_clearance_multiplier if phase != "awake" else 1.) / cfg.ado_clearance_tau_ms
    b = cfg.atp_burn_per_ms
    k = cfg.ado_production_per_ms
    er = recovery + b * effective_load
    ar = clear + k * effective_load
    return recovery / er, k * effective_load / ar, er, ar, (k * recovery / (b * clear))


def endpoint(before, target, rate, dt):
    return target + (before - target) * torch.exp(-rate * dt)


def error(a, b):
    return float((a - b).abs().max())


def owner_audit():
    p = OrganismPhysiology(4)
    start = export_runtime_tree(p)
    start_hash = sha(start)
    load = torch.tensor([0., .1, .4, .8], dtype=torch.float64)
    ca = torch.tensor([0., .03, .05, .1], dtype=torch.float64)
    eff = load + p.physiology_cfg.calcium_load_gain * ca / (ca + p.physiology_cfg.calcium_half_saturation)
    rows = []
    for phase in ("awake", "nrem"):
        restore(p, start, start_hash)
        p.phase = phase
        p.is_awake = phase == "awake"
        # This is a declared phase-controlled short interval, not a phase-switch trial.
        E, A, er, ar, ratio = rates(p, eff, phase)
        relationship = ratio * (1.-E) / (E + ratio*(1.-E))
        relation_err = error(A, relationship)
        require(relation_err < 2e-15, "stationary relation")
        for dt in (1., 7., 25.):
            for mode in ("fixed_point", "off_manifold"):
                restore(p, start, start_hash)
                p.phase = phase
                p.is_awake = phase == "awake"
                if mode == "fixed_point":
                    p.zone_atp = E.clone()
                    p.zone_ado = A.clone()
                else:
                    # Independent initial pools; not sampled from their common load equilibrium.
                    p.zone_atp = torch.tensor([.35,.85,.85,.35],dtype=torch.float64)
                    p.zone_ado = torch.tensor([.75,.75,.1,.1],dtype=torch.float64)
                p.s.lactate = float(p.zone_atp.mean())
                e0,a0 = p.zone_atp.clone(),p.zone_ado.clone()
                phase_before,tick_before,time_before = p.phase,p.tick,p.time_ms
                before_hash = state_hash(p)
                b = p.advance(load,ca_by_zone=ca,dt_ms=dt)
                require(p.phase == phase_before, "phase transitioned; comparison inadmissible")
                require(p.tick == tick_before+1 and p.time_ms == time_before+dt, "clock mismatch")
                expected_e = endpoint(e0,E,er,dt)
                expected_a = endpoint(a0,A,ar,dt)
                errs = (error(p.zone_atp,expected_e),error(p.zone_ado,expected_a))
                require(max(errs)<3e-15, "owner endpoint differs from exact held-load solution")
                require(b["lactate"] == float(p.zone_atp.mean()), "legacy ATP alias mismatch")
                require(error(torch.tensor(p.last_inputs["effective_load"],dtype=torch.float64),eff)<2e-15,
                        "effective load mismatch")
                rows.append(dict(kind="physiology_advance", phase=phase, mode=mode, dt=dt,
                    tick=p.tick,time_ms=p.time_ms, effective_load=p.last_inputs["effective_load"],
                    ATP_initial=e0.tolist(),ADO_initial=a0.tolist(),ATP_actual=p.zone_atp.tolist(),
                    ADO_actual=p.zone_ado.tolist(),ATP_star=E.tolist(),ADO_star=A.tolist(),
                    stationary_curve_ratio=ratio,curve_error=relation_err,
                    endpoint_errors=list(errs),before_sha256=before_hash,after_sha256=state_hash(p)))
    restore(p,start,start_hash)
    rows.append(dict(kind="physiology_restore", owner_sha256=start_hash, restored_sha256=state_hash(p),
                     tick=p.tick,time_ms=p.time_ms))
    return rows


def pattern_hashes(r):
    return {name:sha(getattr(r,name)) for name in (
        "activity","winner_zone","final_source","zonal_eligibility","recurrent_eligibility")}


def summarize_pattern(r, zone):
    a=r.activity
    return dict(hashes=pattern_hashes(r),activity_l2=float(a.norm()),activity_sum=float(a.sum()),
        activity_max=float(a.max()),nonzero=int(torch.count_nonzero(a)),
        winning_target_count=int((r.winner_zone==zone).sum()),
        final_target_count=int((r.final_source==zone).sum()),
        recurrent_count=int((r.final_source==-2).sum()),silent_count=int((r.final_source==-1).sum()),
        local_gain=r.local_chemical_gain.tolist(),zone_eligibility_sum=float(r.zonal_eligibility[zone].sum()),
        recurrent_eligibility_sum=float(r.recurrent_eligibility.sum()))


def _native_factorial(seed, ticks=12):
    torch.manual_seed(seed)
    random.seed(seed)
    p=OrganismPhysiology(4)
    m=SparselyGatedCorticalMoE(4,64,64,seed=seed,collect_telemetry=True)
    mesh=m.synaptic_mesh
    producer_initial=export_runtime_tree(m)
    producer_initial_hash=sha(producer_initial)
    initial=export_runtime_tree(mesh)
    initial_hash=sha(initial)
    replay=load_runtime_tree(type(mesh)(4,64,seed=seed,collect_telemetry=True),initial,
                             _remove_missing_attributes=True)
    require(state_hash(replay)==initial_hash,"initial mesh replay state")
    owner_initial=export_runtime_tree(p)
    owner_initial_hash=sha(owner_initial)
    map_names=("zone_targets","zone_connection_weights","recurrent_targets","recurrent_connection_weights")
    def weights_hash(o):
        return sha({name:getattr(o,name) for name in map_names})
    fixed=weights_hash(mesh)
    L=torch.tensor([.15,.25,.35,.45],dtype=torch.float64)
    rows=[]
    for i in range(ticks):
        pre=export_runtime_tree(mesh)
        prehash=sha(pre)
        # One physiology owner per actual trajectory; caller-held loads are declared
        # input controls. No second metabolism model/debit or training.
        b=p.advance(L,ca_by_zone=torch.zeros(4,dtype=torch.float64),dt_ms=1.)
        require(p.phase=="awake","phase transition")
        ctx=dict(b,zone_atp=p.zone_atp,zone_ado=p.zone_ado,zone_load=p.zone_load,
                 is_sleep_tick=not p.is_awake,learning_enabled=False,
                 ne_baseline=p.physiology_cfg.ne_baseline)
        x=torch.full((1,64),.8+.4*(i%3))
        out=m.step(x,learn=False,organism_context=ctx,capture_mesh_eligibility=True,
                   require_contiguous_mesh_clock=True)
        require(len(out.zone_event_frames)==1,"one observed physical frame required")
        f=out.zone_event_frames[0]
        require(f.tick_id==p.tick==m.global_clock_tick and f.chemistry.tick_id==p.tick,
                "same physical tick")
        require(weights_hash(mesh)==fixed,"native weights changed")
        source=f.spikes_by_zone
        counts=torch.count_nonzero(source,dim=(1,2))
        active=torch.nonzero((counts>0)&(f.zone_weights>0)).flatten().tolist()
        idle=torch.nonzero(counts==0).flatten().tolist()
        z=int(active[0]) if active else 0
        # The target rule depends only on source availability, never on a score
        # outcome. On silent frames zone zero is predeclared.
        chemistry=f.chemistry
        rng=torch.get_rng_state().clone()
        py=random.getstate()
        expected_after=state_hash(mesh)
        retention_owner_hash=state_hash(p)

        def one(label, snapshot, intervention_zone=z, spikes=source):
            restore(replay,pre,prehash)
            q=replay.integrate(spikes,f.zone_weights,chemistry=snapshot,
                tick_id=f.tick_id,capture_eligibility=True,
                prediction_error_by_zone=f.prediction_error_by_zone)
            require(replay.last_tick_id==f.tick_id,"replay clock drift")
            require(weights_hash(replay)==fixed,"replay weights changed")
            require(torch.equal(torch.get_rng_state(),rng) and random.getstate()==py,"replay RNG changed")
            require(state_hash(p)==retention_owner_hash,"replay touched chemistry owner")
            record=summarize_pattern(q,intervention_zone)
            record.update(label=label,mesh_state_sha256=state_hash(replay),zone=intervention_zone,
                          zone_state=snapshot.zone_state.tolist())
            restore(replay,pre,prehash)
            record["restored_sha256"]=state_hash(replay)
            return q,record

        stock,rec=one("stock",chemistry)
        for actual, replayed in [(f.mesh_activity,stock.activity),(f.mesh_winner_zones,stock.winner_zone),
                (f.mesh_final_source,stock.final_source),(f.mesh_zonal_eligibility,stock.zonal_eligibility),
                (f.mesh_recurrent_eligibility,stock.recurrent_eligibility)]:
            require(sha(actual)==sha(replayed),"stock frame replay not byte exact")
        require(rec["mesh_state_sha256"]==expected_after,"stock complete mesh state replay differs")
        records=[rec]
        def intervention(zone,e,a):
            states=chemistry.zone_state.clone()
            states[zone,0]=e
            states[zone,1]=a
            require(torch.equal(states[:,2],chemistry.zone_state[:,2]),"load changed")
            other=torch.arange(4)!=zone
            require(torch.equal(states[other],chemistry.zone_state[other]),"other zone changed")
            return replace(chemistry,zone_state=states)
        arm={}
        for e_name,e in (("low",.35),("high",.85)):
            for a_name,a in (("low",.1),("high",.75)):
                label=f"E_{e_name}_A_{a_name}"
                qq,rr=one(label,intervention(z,e,a))
                gain=float(qq.local_chemical_gain[z])
                candidate=e/(1.+(a/.35)**2)
                require(abs(gain-candidate)<2e-7,"native gain formula mismatch")
                rr["activity_changed_vs_stock"]=int((qq.activity!=stock.activity).sum())
                rr["source_changed_vs_stock"]=int((qq.final_source!=stock.final_source).sum())
                rr["eligibility_max_abs_delta_vs_stock"]=error(qq.zonal_eligibility,stock.zonal_eligibility)
                records.append(rr)
                arm[e_name,a_name]=qq
        for a in ("low","high"):
            require((arm["high",a].activity>=arm["low",a].activity).all(),"ATP monotonicity")
        for e in ("low","high"):
            require((arm[e,"low"].activity>=arm[e,"high"].activity).all(),"ADO monotonicity")
        # No invented silence: naturally observed zero sources are explicitly
        # counted. Where an actual inactive zone exists, move both axes there.
        wrong=next((int(v) for v in idle if v!=z),None)
        wrong_record=None
        if wrong is not None:
            ww,wrong_record=one("wrong_zone",intervention(wrong,.35,.75),wrong)
            require(pattern_hashes(ww)==pattern_hashes(stock),"wrong-zone event path changed")
        if not active:
            for qq in arm.values():
                require(pattern_hashes(qq)==pattern_hashes(stock),"silent source gained new event")
        e_deltas=[error(arm["high",a].activity,arm["low",a].activity) for a in ("low","high")]
        a_deltas=[error(arm[e,"low"].activity,arm[e,"high"].activity) for e in ("low","high")]
        e_source=[int((arm["high",a].final_source!=arm["low",a].final_source).sum()) for a in ("low","high")]
        a_source=[int((arm[e,"low"].final_source!=arm[e,"high"].final_source).sum()) for e in ("low","high")]
        rows.append(dict(kind="actual_cortex_mesh_factorial",seed=seed,tick=f.tick_id,input=x.tolist(),
            source_shape=list(source.shape),source_values=source.tolist(),source_sha256=sha(source),
            source_counts=counts.tolist(),zone_weights=f.zone_weights.tolist(),
            prediction_error_by_zone=f.prediction_error_by_zone.tolist(),
            phase=chemistry.phase,global_state=chemistry.global_state,reference_state=chemistry.reference_state,
            observed_zone_state=chemistry.zone_state.tolist(),active_source_zones=active,
            target_zone=z,pre_mesh_sha256=prehash,native_post_mesh_sha256=expected_after,
            fixed_map_weight_sha256=fixed,owner_chemistry_sha256=retention_owner_hash,
            ATP_max_effect_by_ADO=e_deltas,ADO_max_effect_by_ATP=a_deltas,
            ATP_final_source_changes_by_ADO=e_source,ADO_final_source_changes_by_ATP=a_source,
            arms=records,wrong_zone=wrong_record))
    restore(replay,initial,initial_hash)
    restore(p,owner_initial,owner_initial_hash)
    restore(m,producer_initial,producer_initial_hash)
    rows.append(dict(kind="trajectory_restore",seed=seed,mesh_initial_sha256=initial_hash,
                     mesh_restored_sha256=state_hash(replay),chemistry_initial_sha256=owner_initial_hash,
                     chemistry_restored_sha256=state_hash(p),producer_initial_sha256=producer_initial_hash,
                     producer_restored_sha256=state_hash(m),tick=p.tick,time_ms=p.time_ms))
    return rows


def native_factorial(seed, ticks=12):
    # The disposable producer may itself consume RNG; each one-tick Mesh
    # replay is separately checked and the caller's RNG is restored on exit.
    torch_rng=torch.get_rng_state().clone()
    py_rng=random.getstate()
    try:
        rows=_native_factorial(seed,ticks)
    finally:
        torch.set_rng_state(torch_rng)
        random.setstate(py_rng)
    rows[-1]["caller_torch_rng_sha256"]=sha(torch_rng)
    rows[-1]["restored_torch_rng_sha256"]=sha(torch.get_rng_state())
    require(random.getstate()==py_rng,"caller Python RNG restore")
    return rows


def source_manifest():
    sources={
        "ziwago/organism/physiology.py": (OrganismPhysiology,"00c9668558caf7209d9d27391e4fad718ed2f985f55d4eb096ea27264766c257"),
        "ziwago/cortex/moe_cortex.py": (SparselyGatedCorticalMoE,"e9be382b084c3362a0b91b920e80ef766a634adf9f653e3f12063db665a2c7d9"),
    }
    hashes={}
    for rel,(obj,expected) in sources.items():
        path=Path(inspect.getfile(obj))
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        require(actual==expected, "unexpected native source bytes: "+rel)
        hashes[rel]=actual
    return hashes


def main():
    torch.set_num_threads(1)
    source_hashes=source_manifest()
    checkout=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    rows=[dict(kind="manifest",actual_checkout=checkout,source_hashes=source_hashes,source_pin="4aa429014f4a06ddc96b5140081389e98d477b6b",
           dtype_owner="float64",dtype_mesh="float32",torch_version=torch.__version__,
           seed_list=[71,97],ticks_per_seed=12,linux_cpu_threads=torch.get_num_threads(),
           scope="held physiology and actual Cortex source receipts, replay Mesh only; no Flat/training")]
    rows.extend(owner_audit())
    for seed in (71,97):
        rows.extend(native_factorial(seed))
    for row in rows:
        print(json.dumps(row,sort_keys=True,allow_nan=False))

if __name__=="__main__":
    main()

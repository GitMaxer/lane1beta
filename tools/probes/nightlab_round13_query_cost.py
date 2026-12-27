"""Predeclared equal-budget two-axis finite responses on disposable tiny CPU Flat.

No live training, external model, G3, GPU, slot install or language gain claim.
Run PYTHONPATH=$PWD:$PWD/tests on the experimental checkout.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.trace_capture import validate_zonal_destination_support
from tools.probes.mesh_delivery_audit import audit_mesh_delivery
from tools.probes.nightlab_round05_native_response import fixture, controlled_inputs, _mesh_receipt

AXES=np.eye(2,dtype=np.float64)
HADAMARD=np.array([[1.,1.],[1.,-1.]])/math.sqrt(2.)
FIELD_NAMES=("activity","read","score")
RADIUS=.5
# Directions and radii fixed before measuring. Same exact anchor and input,
# withheld intervention directions (not independent semantic families).
HELDOUT_DIRECTIONS=((.6,.8),(-.8,.6))
HELDOUT_RADII=(.25,.5)


def capture_query(core, anchor, anchor_sha, coordinate, *, windows=1):
    """Time each actual query stage and verify exact rollback in finally."""
    timings={}
    query_start=time.perf_counter()
    def timed(name,fn):
        t=time.perf_counter()
        try:return fn()
        finally:timings[name]=timings.get(name,0.)+(time.perf_counter()-t)
    coordinate=np.asarray(coordinate,dtype=np.float64)
    if coordinate.shape!=(2,) or not np.isfinite(coordinate).all() or np.linalg.norm(coordinate)>.5000001:
        raise ValueError("fixed bounded two-zone response coordinate required")
    if (core.moe_cortex.n_columns!=3 or core.moe_cortex.neurons_per_column!=128
            or core.moe_cortex.synaptic_mesh.zone_connection_weights.device.type!="cpu"):
        raise ValueError("this probe only authorizes the disposable CPU fixture")
    timed("restore_before",lambda:core.load_runtime_state(anchor,remove_missing_attributes=True))
    def check_anchor():
        sha=data_sha256(core.export_runtime_state())
        if sha!=anchor_sha:raise AssertionError("query anchor mismatch")
        return sha
    timed("state_check_before",check_anchor)
    start_tick=int(core.chemistry.tick)
    try:
        mesh=core.moe_cortex.synaptic_mesh
        loop=core.spiking_language_loop
        def intervention():
            measured=[];norms=[];row_residual=[]
            for zone,value in enumerate(coordinate):
                w=mesh.zone_connection_weights[zone]
                base=w.clone()
                scale=torch.minimum(base[...,0],base[...,1])
                delta=scale*float(value)
                with torch.no_grad():
                    w[...,0].copy_(base[...,0]+delta)
                    w[...,1].copy_(base[...,1]-delta)
                if not torch.equal(w>0,base>0):
                    raise AssertionError("positive support changed")
                row_residual.append(float((w.sum(-1)-base.sum(-1)).abs().max()))
                if row_residual[-1]!=0.0:
                    raise AssertionError("row mass changed")
                measured.append(float(((w[...,0]-base[...,0])/scale).double().mean()))
                norms.append(float((w-base).double().norm()))
            return measured,norms,row_residual
        measured,norms,row_residual=timed("intervention",intervention)
        map_sha=timed("map_validation",lambda:_mesh_receipt(mesh))
        fields={name:[] for name in FIELD_NAMES};sources=[];spikes=[];ticks=[];fresh=[];events=[]
        for pos,x in enumerate(controlled_inputs(windows)):
            def capture():
                out=core.life.present(core,x,plastic_override=False,
                    hippocampal_learning_override=False,route_lock_ids=[0,1])
                out.language_onset=pos==0
                score=loop.predict(out,loop.token_ids).detach().clone()
                read=loop.decoder_input(loop.last_features).detach().clone()
                frames=out.zone_event_frames
                row=dict(activity=torch.stack([f.mesh_activity for f in frames]).clone(),
                         source=torch.stack([f.mesh_final_source for f in frames]).clone(),
                         spikes=torch.stack([f.spikes_by_zone for f in frames]).clone(),
                         read=read,score=score,frames=frames,out=out)
                return row
            row=timed("native_capture",capture)
            def validate():
                validate_zonal_destination_support(loop,row["out"])
                ledger=audit_mesh_delivery(row["frames"],mesh.zone_targets,
                    mesh.zone_connection_weights,frozen_map_declared=True)
                if not all(torch.equal(f.zone_afferents[0],f.zone_afferents[1]) for f in row["frames"]):
                    raise AssertionError("shared afferent changed")
                expected=row["read"].to(loop.w_projector)@loop.w_projector
                if not torch.equal(row["score"],expected.to(row["score"])):
                    raise AssertionError("score identity violated")
                return [z["final_wins"] for z in ledger["zones"]]
            fresh.append(timed("physical_validation",validate))
            for name in FIELD_NAMES:fields[name].append(row[name].reshape(-1).double())
            sources.append(row["source"].reshape(-1));spikes.append(row["spikes"].reshape(-1))
            ticks.extend(f.tick_id for f in row["frames"]);events.append(bool(loop.last_spike_nonzero))
        if timed("map_validation",lambda:_mesh_receipt(mesh))!=map_sha:
            raise AssertionError("native frozen map changed during capture")
        fields={key:torch.cat(value) for key,value in fields.items()}
        sources=torch.cat(sources);spikes=torch.cat(spikes)
        if len(ticks)!=core.chemistry.tick-start_tick:
            raise AssertionError("tick receipt count differs from actual clock delta")
        receipt_sha=timed("response_digest",lambda:data_sha256((fields,sources,spikes,ticks)))
        end_state_sha=timed("end_state_receipt",lambda:data_sha256(core.export_runtime_state()))
        result=dict(fields=fields,sources=sources,spikes=spikes,ticks=ticks,
                    actual_coordinate=measured,weight_delta_l2=norms,row_mass_residual=row_residual,
                    eventful=events,fresh=fresh,receipt_sha=receipt_sha,end_state_sha=end_state_sha)
    finally:
        timed("restore_after",lambda:core.load_runtime_state(anchor,remove_missing_attributes=True))
        restored_sha=timed("state_check_after",check_anchor)
    result["restored_sha"]=restored_sha;result["timings_s"]=timings
    result["wall_seconds"]=time.perf_counter()-query_start
    return result


def layouts(radius=RADIUS):
    return {name:np.stack([sign*radius*d for d in basis for sign in (+1,-1)])
            for name,basis in (("axes",AXES),("hadamard",HADAMARD))}


def fit_centered(queries, field):
    """Two signed secants from exact measured coordinates, no validation fit."""
    if len(queries)!=4:raise ValueError("two fixed signed pairs required")
    X=np.stack([np.asarray(queries[i]["actual_coordinate"])-np.asarray(queries[i+1]["actual_coordinate"])
                for i in (0,2)])
    Y=np.stack([(queries[i]["fields"][field]-queries[i+1]["fields"][field]).numpy()
                for i in (0,2)])
    if not np.isfinite(X).all() or np.linalg.matrix_rank(X)!=2:
        raise ValueError("measured query directions must span both coordinates")
    return np.linalg.solve(X,Y),X


def errors(center, validation, field, J):
    center_v=center["fields"][field].numpy()
    actual=np.stack([q["fields"][field].numpy()-center_v for q in validation])
    design=np.stack([q["actual_coordinate"] for q in validation])
    prediction=design@J
    residual=prediction-actual
    actual_norm=float(np.linalg.norm(actual))
    rmse=float(np.sqrt(np.mean(residual**2)))
    return dict(rmse=rmse,zero_model_rmse=float(np.sqrt(np.mean(actual**2))),
                relative_frobenius=(float(np.linalg.norm(residual))/actual_norm if actual_norm else None),
                directional_error_l2=np.linalg.norm(residual,axis=1).tolist(),
                actual_delta_l2=np.linalg.norm(actual,axis=1).tolist())


def study(*, seed=19,dwell=6,windows=1,capacitance=2.,ff_strength=.05):
    study_start=time.perf_counter()
    core=fixture(seed,capacitance=capacitance,ff_strength=ff_strength,dwell=dwell)
    fixture_seconds=time.perf_counter()-study_start
    t=time.perf_counter();anchor=core.export_runtime_state();anchor_sha=data_sha256(anchor)
    anchor_seconds=time.perf_counter()-t
    # Pin query identities, budget and order before any response is seen.
    designs=layouts()
    validation=np.stack([sign*r*np.asarray(v) for r in HELDOUT_RADII
                         for v in HELDOUT_DIRECTIONS for sign in (+1,-1)])
    schedule=[("center",0,np.zeros(2)),("center_repeat",0,np.zeros(2))]
    # Interleave the two layouts to reduce sequential timing confounding.
    for i in range(4):
        for name in designs:schedule.append((name,i,designs[name][i]))
    schedule.extend(("heldout",i,v) for i,v in enumerate(validation))
    protocol_sha=data_sha256(dict(seed=seed,dwell=dwell,windows=windows,
        capacitance=capacitance,ff_strength=ff_strength,designs={k:v.tolist() for k,v in designs.items()},
        heldout=validation.tolist(),schedule=[(name,i,v.tolist()) for name,i,v in schedule]))
    records={};summary=[]
    for group,i,coord in schedule:
        q=capture_query(core,anchor,anchor_sha,coord,windows=windows)
        records[group,i]=q
        summary.append(dict(group=group,index=i,coordinate=coord.tolist(),
            actual_coordinate=q["actual_coordinate"],weight_delta_l2=q["weight_delta_l2"],
            row_mass_residual=q["row_mass_residual"],ticks=q["ticks"],eventful=q["eventful"],
            fresh=q["fresh"],receipt_sha=q["receipt_sha"],end_state_sha=q["end_state_sha"],
            restored_sha=q["restored_sha"],
            timings_s=q["timings_s"],wall_seconds=q["wall_seconds"]))
    center=records["center",0];repeat=records["center_repeat",0]
    assert center["receipt_sha"]==repeat["receipt_sha"]
    assert center["end_state_sha"]==repeat["end_state_sha"]
    held=[records["heldout",i] for i in range(len(validation))]
    scoring={}
    for name in designs:
        train=[records[name,i] for i in range(4)]
        metrics={};fit_seconds=0.;validate_seconds=0.
        for field in FIELD_NAMES:
            t=time.perf_counter();J,X=fit_centered(train,field);fit_seconds+=time.perf_counter()-t
            t=time.perf_counter();m=errors(center,held,field,J);validate_seconds+=time.perf_counter()-t
            m["secant_rank_above_1e_8"]=int((np.linalg.svd(J,compute_uv=False)>1e-8).sum())
            metrics[field]=m
        even=[]
        for i in (0,2):
            even.append({field:float((train[i]["fields"][field]+train[i+1]["fields"][field]-2*center["fields"][field]).norm()/2) for field in FIELD_NAMES})
        scoring[name]=dict(metrics=metrics,measured_secant_design=X.tolist(),
            pair_condition=float(np.linalg.cond(X)),even_residual_l2=even,
            fitting_seconds=fit_seconds,heldout_scoring_seconds=validate_seconds,
            train_queries=4,train_physical_ticks=sum(len(q["ticks"]) for q in train))
    for row in summary:
        q=records[row["group"],row["index"]]
        row["winner_changes_vs_center"]=int((q["sources"]!=center["sources"]).sum())
        row["spike_changes_vs_center"]=int((q["spikes"]!=center["spikes"]).sum())
    totals={}
    for row in summary:
        for name,t in row["timings_s"].items():totals[name]=totals.get(name,0.)+t
    assert data_sha256(core.export_runtime_state())==anchor_sha
    return dict(status="BOUNDED_OFFLINE_QUERY_COST_ONLY",anchor_sha=anchor_sha,
        protocol_sha=protocol_sha,restore_sha=anchor_sha,controls=dict(seed=seed,dwell=dwell,
        windows=windows,capacitance=capacitance,ff_strength=ff_strength,radius=RADIUS),
        query_count=len(summary),physical_ticks=sum(len(row["ticks"]) for row in summary),
        study_wall_seconds=time.perf_counter()-study_start,
        fixture_seconds=fixture_seconds,anchor_export_hash_seconds=anchor_seconds,
        group_wall_seconds={name:sum(row["wall_seconds"] for row in summary if row["group"]==name)
                            for name in ("center","center_repeat","axes","hadamard","heldout")},
        anchor_restore_count=2*len(summary),anchor_sha_check_count=2*len(summary),
        end_state_receipt_count=len(summary),
        queries=summary,query_total_seconds=totals,layout_results=scoring,
        shared_heldout_queries=len(held),center_repeat_exact=True,
        same_anchor_direction_holdout_only=True,gradient_claimed=False,
        semantic_generalization_claimed=False,release_permitted=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick",action="store_true")
    args=parser.parse_args();torch.set_num_threads(1)
    result=study(dwell=3,capacitance=.1,ff_strength=2.) if args.quick else study()
    print(json.dumps(result,sort_keys=True,allow_nan=False))

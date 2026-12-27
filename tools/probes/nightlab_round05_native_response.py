"""Bounded same-owner response geometry on a genuine tiny CPU Flat fixture.

No production checkpoint, language-quality, derivative, slot-release or trainer
claim. Run with PYTHONPATH=$PWD:$PWD/tests on the experimental checkout.
"""
from __future__ import annotations

import argparse
import json
import random
from unittest.mock import patch

import numpy as np
import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.trace_capture import validate_zonal_destination_support
from ziwago.cognition.language.speech_trace import grounded_zone_trace
from tools.probes.mesh_delivery_audit import audit_mesh_delivery

BLOCKS = ((0,64),(64,128),(128,384),(384,512),(512,516))
DIRECTIONS = ("mesh0", "mesh1", "dormant_mesh2", "feedback_0_to_1", "cortex_fb1", "cortex_ff1", "mesh0_redistribute")


def fixture(seed: int, *, capacitance: float, ff_strength: float, dwell: int):
    from test_v19_spiking_language import (
        tiny_core, SparselyGatedCorticalMoE, OrganismPhysiology, SONReflectiveColumn)
    from ziwago.organism.integrated import IntegrationConfig
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    core = tiny_core()
    core.moe_cortex = SparselyGatedCorticalMoE(3,128,64,seed=seed,collect_telemetry=True)
    for i, col in enumerate(core.moe_cortex.columns):
        col.pyr.cfg.stochastic=False
        col.pyr.cfg.c_m=capacitance
        # Deliberately controlled zone weight specialization. All exposed zones
        # still receive exactly the same physical afferent; no new input path.
        col.w_ff.w_slow.zero_(); col.w_ff.w_fast.zero_()
        col.w_ff.mask.fill_(True); col.w_ff.enable_block_sparse=False
        col.w_ff.w_slow[i*32:(i+2)*32].fill_(ff_strength)
    core.chemistry=OrganismPhysiology(3)
    core.son_column=SONReflectiveColumn(n_son_neurons=32,n_observed_columns=3,d_vec=64,seed=seed)
    core.spiking_language_loop=CoincidenceLanguageLoop(core.moe_cortex,seed=seed+1)
    core.spiking_language_loop.ensure_tokens(list(range(32)))
    core.spiking_language_loop.learning_enabled=False
    core.enable_integrated_organism(IntegrationConfig(ticks_per_token=dwell,language_full_window=True))
    core._neuromod_reference=core._raw_neuromod_gains()
    return core


def controlled_inputs(windows: int):
    if windows not in (1,2):
        raise ValueError("bounded one or two logical windows required")
    return (torch.ones(64)*.1, torch.linspace(.05,.15,64))[:windows]


def _parameter(core, direction):
    m=core.moe_cortex
    if direction in ("mesh0", "mesh1", "dormant_mesh2", "mesh0_redistribute"):
        idx={"mesh0":0,"mesh1":1,"dormant_mesh2":2,"mesh0_redistribute":0}[direction]
        return m.synaptic_mesh.zone_connection_weights[idx]
    if direction=="feedback_0_to_1":
        return m.inter_column_32x32[(0,1)].block_weights
    if direction=="cortex_fb1":
        return m.columns[1].w_fb.w_slow
    if direction=="cortex_ff1":
        return m.columns[1].w_ff.w_slow
    raise ValueError("unknown bounded intervention direction")


def _mesh_receipt(mesh):
    return data_sha256((mesh.zone_targets,mesh.zone_connection_weights,
                        mesh.recurrent_targets,mesh.recurrent_connection_weights))


def _physical(core, windows, *, observe_feedback):
    """Use actual Integrated.present and SLL.predict; only read after each tick."""
    loop=core.spiking_language_loop
    mesh=core.moe_cortex.synaptic_mesh
    before_map=_mesh_receipt(mesh)
    feedback=[]
    tick=type(core.life).tick
    def observed_tick(life, owner, x, **kw):
        out=tick(life,owner,x,**kw)
        active=out.zone_event_frames[-1].active_zone_ids
        # The receipt is owned by the probe, not persistent state. Read the
        # real consumed feedback and current potentials before next overwrite.
        feedback.append(dict(tick_id=owner.chemistry.tick,
            active=tuple(active),
            x_fb=torch.stack([owner.moe_cortex.columns[i]._last_x_fb[0].detach().clone() for i in sorted(active)]),
            v_a=torch.stack([owner.moe_cortex.columns[i].pyr.v_a[0].detach().clone() for i in sorted(active)]),
            v_s=torch.stack([owner.moe_cortex.columns[i].pyr.v_s[0].detach().clone() for i in sorted(active)])))
        return out
    from contextlib import nullcontext
    result=[]
    scope=patch.object(type(core.life),"tick",observed_tick) if observe_feedback else nullcontext()
    with scope:
        for position, x in enumerate(controlled_inputs(windows)):
            out=core.life.present(core,x,plastic_override=False,
                hippocampal_learning_override=False,route_lock_ids=[0,1])
            out.language_onset=position==0
            # Structural support and actual raw/final delivery accounting are
            # independent checks. No supplied spikes, fake Mesh or decoder.
            validate_zonal_destination_support(loop,out)
            ledger=audit_mesh_delivery(out.zone_event_frames,mesh.zone_targets,
                                       mesh.zone_connection_weights,frozen_map_declared=True)
            frames=out.zone_event_frames
            if not all(torch.equal(f.zone_afferents[0],f.zone_afferents[1]) for f in frames):
                raise AssertionError("shared physical input control violated")
            score=loop.predict(out,loop.token_ids).detach().clone()
            feature=loop.last_features.detach().clone()
            read=loop.decoder_input(feature).detach().clone()
            expected=read.to(loop.w_projector)@loop.w_projector
            if not torch.equal(score,expected.to(score)):
                raise AssertionError("native decoder score receipt mismatch")
            field=grounded_zone_trace(frames,n_zones=3,width=64,bins=loop.temporal_bins)
            result.append(dict(position=position,
                ticks=[f.tick_id for f in frames],
                source=torch.stack([f.mesh_final_source for f in frames]).clone(),
                raw_source=torch.stack([f.mesh_winner_zones for f in frames]).clone(),
                spikes=torch.stack([f.spikes_by_zone for f in frames]).clone(),
                activity=torch.stack([f.mesh_activity for f in frames]).clone(),
                ff=torch.stack([f.zone_afferents for f in frames]).clone(),
                route=torch.stack([f.zone_weights for f in frames]).clone(),
                grounded=field.detach().clone(),feature=feature,read=read,score=score,
                eventful=bool(loop.last_spike_nonzero),delivery=ledger))
    if before_map!=_mesh_receipt(mesh):
        raise RuntimeError("unexpected Mesh topology/weight mutation during frozen trial")
    return dict(result=result,feedback=feedback,runtime=data_sha256(core.export_runtime_state()),
                physical_ticks=int(core.chemistry.tick))


def paired_trial(core, anchor, direction=None, scale=0., *, windows=1, observe_feedback=True):
    """Only a disposable tiny CPU fixture. Restore exact anchor even on failure."""
    if (core.moe_cortex.n_columns!=3 or core.moe_cortex.neurons_per_column!=128
            or core.moe_cortex.synaptic_mesh.zone_connection_weights.device.type!="cpu"
            or not -.75<=scale<=.75 or windows not in (1,2)):
        raise ValueError("bounded disposable CPU fixture required")
    digest=data_sha256(anchor)
    core.load_runtime_state(anchor,remove_missing_attributes=True)
    if data_sha256(core.export_runtime_state())!=digest:
        raise RuntimeError("anchor restore failed before trial")
    try:
        weight_sha=None; delta_norm=0.; weight_diagnostics=[]
        if direction is not None:
            directions=(direction,) if isinstance(direction,str) else tuple(direction)
            if not directions or len(directions)>2 or len(set(directions))!=len(directions):
                raise ValueError("bounded disjoint intervention axes required")
            if len(directions)==2 and set(directions)!={"mesh0","mesh1"}:
                raise ValueError("joint intervention only for independent zone maps")
            delta_sq=0.; shas=[]
            for name in directions:
                w=_parameter(core,name)
                base=w.detach().clone()
                with torch.no_grad():
                    if name=="mesh0_redistribute":
                        # Positive-support, row-mass-preserving alternative to
                        # intentionally off-manifold uniform scaling. Existing
                        # two destination contacts exchange exactly equal mass.
                        delta=torch.minimum(base[...,0],base[...,1])*scale
                        w[...,0].copy_(base[...,0]+delta)
                        w[...,1].copy_(base[...,1]-delta)
                    else:
                        w.copy_(base*(1+scale))
                if 'mesh' in name:
                    weight_diagnostics.append(dict(axis=name,
                        positive_support_unchanged=torch.equal(w>0,base>0),
                        max_row_sum_delta=float((w.sum(-1)-base.sum(-1)).abs().max())))
                delta_sq+=float((w-base).double().square().sum())
                shas.append(data_sha256(w))
            delta_norm=delta_sq**.5
            weight_sha=shas[0] if len(shas)==1 else data_sha256(tuple(shas))
        out=_physical(core,windows,observe_feedback=observe_feedback)
        out.update(delta_norm=delta_norm,weight_sha=weight_sha,weight_diagnostics=weight_diagnostics)
        return out
    finally:
        core.load_runtime_state(anchor,remove_missing_attributes=True)
        if data_sha256(core.export_runtime_state())!=digest:
            raise RuntimeError("paired trial rollback did not recover exact anchor")


def _norm(x):
    return float(x.detach().double().norm())


def _flat(data,field):
    return torch.cat([p[field].reshape(-1).double() for p in data['result']])


def summarize(base, other):
    rows=[]
    for a,b in zip(base['result'],other['result'],strict=True):
        delta=b['feature']-a['feature']
        rows.append(dict(position=a['position'],
            raw_winner_changes=int((a['raw_source']!=b['raw_source']).sum()),
            final_source_changes=int((a['source']!=b['source']).sum()),
            spike_cell_changes=int((a['spikes']!=b['spikes']).sum()),
            fresh_by_zone=[z['final_wins'] for z in b['delivery']['zones']],
            structural_reach_by_zone=[z['event_reachable_destination_count'] for z in b['delivery']['zones']],
            mesh_delta_l2=_norm(b['activity']-a['activity']),
            common_drive_max_abs_delta=float((b['ff']-a['ff']).abs().max()),
            ground_trace_delta_l2=_norm(b['grounded']-a['grounded']),
            feature_block_l2=[_norm(delta[i:j]) for i,j in BLOCKS],
            prefix384_max_abs_delta=float(delta[:384].abs().max()),
            native_read_delta_l2=_norm(b['read']-a['read']),
            native_score_delta_l2=_norm(b['score']-a['score']),
            top1=int(b['score'].argmax()) if b['eventful'] else None,
            eventful=b['eventful']))
    fb_delta=[];a_delta=[];s_delta=[]
    for a,b in zip(base['feedback'],other['feedback'],strict=True):
        assert a['active']==b['active'] or set(a['active'])==set(b['active'])
        fb_delta.append(_norm(b['x_fb']-a['x_fb']))
        a_delta.append(_norm(b['v_a']-a['v_a']))
        s_delta.append(_norm(b['v_s']-a['v_s']))
    return dict(rows=rows,fb_delta_by_tick=fb_delta,apical_voltage_delta_by_tick=a_delta,
                somatic_voltage_delta_by_tick=s_delta,delta_weight_l2=other['delta_norm'],
                intervention_sha=other['weight_sha'],weight_diagnostics=other['weight_diagnostics'])


def geometry(base, arms, h):
    def response(field,radius):
        plus,minus=arms[radius],arms[-radius]
        xp,xn=_flat(plus,field),_flat(minus,field)
        center=_flat(base,field)
        return (xp-xn)/(2*radius),(xp+xn-2*center)/(2*radius)
    out={}
    for field in ('activity','read','score'):
        full,e=response(field,h);half,e2=response(field,h/2)
        # Direction scale is relative to the original parameter tensor, not a
        # unit vector. Disclose approximate per-unit-weight response using
        # the *materialized* two-sided intervention norms, not nominal size.
        unit_weight_distance=arms[h/2]['delta_norm']+arms[-h/2]['delta_norm']
        per_weight=(_norm(_flat(arms[h/2],field)-_flat(arms[-h/2],field))/unit_weight_distance
                    if unit_weight_distance>0 else None)
        out[field]=dict(odd_h_l2=_norm(full),odd_half_l2=_norm(half),
            odd_disagreement_l2=_norm(full-half),even_h_l2=_norm(e),even_half_l2=_norm(e2),
            odd_half_l2_per_unit_weight=per_weight,
            odd_disagreement_fraction=(_norm(full-half)/_norm(half) if _norm(half)>0 else None))
    return out


def study(seed,*,capacitance,ff_strength,dwell,windows,h,directions=DIRECTIONS):
    core=fixture(seed,capacitance=capacitance,ff_strength=ff_strength,dwell=dwell)
    anchor=core.export_runtime_state();anchor_sha=data_sha256(anchor)
    base=paired_trial(core,anchor,windows=windows)
    # Observer positive control: complete raw output/runtime exactly unchanged.
    plain=paired_trial(core,anchor,windows=windows,observe_feedback=False)
    assert base['runtime']==plain['runtime']
    assert data_sha256(base['result'])==data_sha256(plain['result'])
    reports={}; measured={}
    for direction in directions:
        arms={value:paired_trial(core,anchor,direction,value,windows=windows)
              for value in (h,-h,h/2,-h/2)}
        measured[direction]=arms
        reports[direction]=dict(arms={str(v):summarize(base,record) for v,record in arms.items()},
                                response_geometry=geometry(base,arms,h))
    mixed=[]
    if 'mesh0' in measured and 'mesh1' in measured:
        for radius in (h/2,-h/2):
            joint=paired_trial(core,anchor,('mesh0','mesh1'),radius,windows=windows)
            interaction={}
            for field in ('activity','read','score'):
                a,b,c=(_flat(measured['mesh0'][radius],field),_flat(measured['mesh1'][radius],field),_flat(base,field))
                j=_flat(joint,field)
                denominator=_norm(a-c)+_norm(b-c)
                interaction[field]=dict(mixed_residual_l2=_norm(j-a-b+c),
                    mixed_residual_fraction=(_norm(j-a-b+c)/denominator if denominator>0 else None),
                    joint_delta_l2=_norm(j-c))
            mixed.append(dict(relative_radius=radius,interaction=interaction,joint=summarize(base,joint)))
    spectrum={}
    for field in ('read','score'):
        axes=[]
        for direction in directions:
            a,b=measured[direction][h/2],measured[direction][-h/2]
            distance=a['delta_norm']+b['delta_norm']
            axes.append((_flat(a,field)-_flat(b,field))/distance if distance>0 else torch.zeros_like(_flat(base,field)))
        v=torch.linalg.svdvals(torch.stack(axes,dim=1))
        spectrum[field]=dict(directions=list(directions),singular_values=v.tolist(),
                             observed_rank_above_1e_5=int((v>1e-5).sum()),threshold=1e-5)
    final=data_sha256(core.export_runtime_state())
    assert final==anchor_sha
    return dict(seed=seed,capacitance=capacitance,ff_strength=ff_strength,dwell=dwell,
        windows=windows,h=h,anchor_sha=anchor_sha,restored_sha=final,
        source_receipt_sha=data_sha256(base['result']),ordinary_runtime_sha=base['runtime'],
        observer_identity=True,baseline=dict(rows=[dict(position=p['position'],eventful=p['eventful'],
            ticks=p['ticks'],fresh_by_zone=[z['final_wins'] for z in p['delivery']['zones']],
            total_spikes_by_tick=p['spikes'].sum(dim=(2,3)).tolist(),
            ff_max_cross_zone_delta=0.,top1=int(p['score'].argmax()) if p['eventful'] else None)
            for p in base['result']],fb_norm_by_tick=[_norm(f['x_fb']) for f in base['feedback']]),
        directions=reports,joint_mesh_interactions=mixed,finite_response_spectrum=spectrum,
        independent_arm_count=2+4*len(directions)+len(mixed),
        physical_ticks_measured=(2+4*len(directions)+len(mixed))*dwell*windows,
        derivative_claimed=False,language_quality_claimed=False,release_permitted=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick',action='store_true')
    args=parser.parse_args();torch.set_num_threads(1)
    if args.quick:
        result=[study(19,capacitance=.1,ff_strength=2.,dwell=3,windows=1,h=.5,
                      directions=('mesh0','dormant_mesh2'))]
    else:
        result=[study(19,capacitance=.1,ff_strength=2.,dwell=3,windows=1,h=.5,
                      directions=('mesh0','mesh1','dormant_mesh2')),
                study(19,capacitance=2.,ff_strength=.05,dwell=6,windows=2,h=.5),
                study(73,capacitance=1.,ff_strength=.05,dwell=6,windows=1,h=.5,
                      directions=('mesh0','feedback_0_to_1','cortex_fb1'))]
    print(json.dumps(result,sort_keys=True,allow_nan=False))

if __name__=='__main__':
    main()

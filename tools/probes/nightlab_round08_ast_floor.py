"""Actual CPU integrated AST fallback scale and first-tick contrast witness.

No new runtime control, training, labels, routing override, or G3. The
nonuniform arm deliberately sets an existing physical input for one tick;
not a claim that the five AST names have verified cortical mappings.
"""
import argparse
import json
from pathlib import Path
import torch
from tools.probes.nightlab_round05_native_response import fixture
from ziwago.organism.trainer_handoff import data_sha256


def trace(core, floor, nonuniform=False):
    start=int(core.chemistry.tick)
    old_cfg=core.son_column.ast.cfg.alpha_ast
    anchor=data_sha256(core.export_runtime_state())
    rows=[]
    try:
        with core.evaluation_context():
            core.son_column.ast.cfg.alpha_ast=floor
            core.life.ast_priority.fill_(floor)
            if nonuniform:
                core.life.ast_priority.copy_(torch.linspace(.1,1.,64))
            for i in range(8):
                priority=core.life.ast_priority.detach().clone()
                x=(.1+(.03 if i>=4 else 0.))*torch.linspace(.5,1.5,64)
                out=core.life.tick(core,x,hippocampal_learning_override=False)
                f=out.zone_event_frames[-1]
                ast=core.son_column.organism_reflection['ast']['attention_state']
                rows.append(dict(tick=int(core.chemistry.tick),prior=priority,
                    actual_gate=core.life.trn.gate.detach().clone(),
                    route=f.zone_weights.detach().clone(),active=list(f.active_zone_ids),
                    afferent=f.zone_afferents.detach().clone(),
                    spikes=f.spikes_by_zone.detach().clone(),
                    mesh_source=f.mesh_final_source.detach().clone(),
                    mesh_activity=f.mesh_activity.detach().clone(),
                    fo_h=core.life.fo.h_t.detach().clone(),
                    ast_logits=core.son_column.ast.prob.detach().clone(),
                    ast_focus=ast['current_focus'],supervised=ast['supervision_available'],
                    next_priority=core.life.ast_priority.detach().clone()))
                assert not ast['supervision_available']
                assert torch.equal(rows[-1]['next_priority'],torch.full_like(priority,floor))
            used=int(core.chemistry.tick)-start
            assert used==8
    finally:
        core.son_column.ast.cfg.alpha_ast=old_cfg
    assert data_sha256(core.export_runtime_state())==anchor
    return rows,anchor,used


def compare(a,b):
    pairs=[]
    for x,y in zip(a,b,strict=True):
        def norm(k):return float((x[k].double()-y[k].double()).norm())
        def different(k):return int((x[k]!=y[k]).count_nonzero())
        pairs.append(dict(tick=x['tick'],gate_l2=norm('actual_gate'),route_l2=norm('route'),
             afferent_l2=norm('afferent'),mesh_activity_l2=norm('mesh_activity'),
             fo_h_l2=norm('fo_h'),ast_probability_l2=norm('ast_logits'),
             active_equal=x['active']==y['active'],spike_cells_changed=different('spikes'),
             mesh_destinations_changed=different('mesh_source')))
    return pairs


def study(seed):
    core=fixture(seed,capacitance=.1,ff_strength=2.,dwell=3)
    anchor=data_sha256(core.export_runtime_state())
    baseline,receipt,ticks=trace(core,.1)
    arms={}
    for name,value,nonuniform in [('uniform_0',0.,False),('uniform_0.7',.7,False),
                                  ('uniform_1',1.,False),('nonuniform_one_tick',.1,True),
                                  ('repeat',.1,False)]:
        arm,rest,actual_ticks=trace(core,value,nonuniform)
        assert rest==anchor==receipt and data_sha256(core.export_runtime_state())==anchor
        if name=='repeat':assert data_sha256(arm)==data_sha256(baseline)
        arms[name]=dict(actual_ticks=actual_ticks,comparison=compare(baseline,arm),
             prior_span=[float(r['prior'].max()-r['prior'].min()) for r in arm],
             actual_gate_sha=[data_sha256(r['actual_gate']) for r in arm],
             active=[r['active'] for r in arm],raw_receipt_sha=data_sha256(arm),
             first_gate=arm[0]['actual_gate'].tolist(),first_prior=arm[0]['prior'].tolist())
    return dict(seed=seed,anchor=anchor,restored=data_sha256(core.export_runtime_state()),
        actual_ticks=ticks+sum(v['actual_ticks'] for v in arms.values()),
        baseline=dict(raw_receipt_sha=data_sha256(baseline),actual_gate_sha=[data_sha256(r['actual_gate']) for r in baseline],
                      active=[r['active'] for r in baseline],first_gate=baseline[0]['actual_gate'].tolist(),
                      first_prior=baseline[0]['prior'].tolist(),actual_ticks=ticks),arms=arms)


def near_tie_control():
    """Demonstrate the finite-precision limitation of common-mode invariance.

    This is an artificial router boundary fixture, not typical learned logits.
    Existing native route and integrated tick are unmodified. Zero router weights
    and distinct tiny homeostatic thresholds are real fixture parameters.
    """
    core=fixture(19,capacitance=.1,ff_strength=2.,dwell=3)
    core.moe_cortex.w_router.zero_()
    eps=2.**-29
    core.moe_cortex.homeostatic_expert_theta.copy_(torch.tensor([0.,-eps,-2*eps]))
    before=data_sha256(core.export_runtime_state());rows={}
    for floor in (.5,0.):
        with core.evaluation_context():
            core.life.ast_priority.fill_(floor)
            out=core.life.tick(core,torch.linspace(.05,.15,64),hippocampal_learning_override=False)
            f=out.zone_event_frames[-1]
            # Native route receives these affine prior logits at tick 1 (no
            # prior expert history). This vector is an independent FP32 oracle.
            translated=torch.tensor([0.,eps,2*eps])+(floor-.5)
            rows[str(floor)]=dict(translation=translated.tolist(),
                active=list(f.active_zone_ids),gate=core.life.trn.gate.tolist(),
                route=f.zone_weights.tolist(),raw_frame_sha=data_sha256((f.zone_afferents,
                    f.zone_weights,f.spikes_by_zone,f.mesh_final_source)),tick=int(core.chemistry.tick))
        assert data_sha256(core.export_runtime_state())==before
    assert rows['0.5']['active']!=rows['0.0']['active']
    assert rows['0.5']['gate']==rows['0.0']['gate']
    return dict(anchor=before,restored=data_sha256(core.export_runtime_state()),fixture_epsilon=eps,
                actual_ticks=2,arms=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args()
    torch.set_num_threads(1)
    report=dict(mode='OFFLINE_NATIVE_AST_COMMON_MODE_CONTROL',studies=[study(19),study(73)],
                near_tie=near_tie_control(),release_permitted=False,dynamic_change_proposed=False)
    Path(a.output).write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':main()

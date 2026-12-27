"""Small CPU causal audit for the ZANO native-admission research branch.

Run from repository root with installed project and pytest dev dependency:
    python tools/probes/zano_native_admission.py
Uses deterministic native unit-test fixtures, synthetic intervention/credit
and no master checkpoint or GPU. Does not alter the trainer or enable a
default physiology mode. Report is not G3 language-quality evidence.
"""
from pathlib import Path
import copy
import json
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tests"))
from test_zano_native_admission import _glial_arm,_tick,_budget_fixture,_budget_args,_owner_hash,_syn
from ziwago.cortex.mesh_metabolic_admission import admit_zonal_credit
from ziwago.cortex.moe_cortex import CorticalSynapticMesh

def run():
    torch.set_num_threads(1)
    glial=[]
    for ca in (.2,.8,1.6):
        for h2s in (False,True):
            for enabled in (False,True):
                core=_glial_arm(h2s,enabled,ca)
                _tick(core)
                contexts=[c._mod_ctx for c in core.moe_cortex.columns]
                glial.append(dict(prior_ca=ca,h2s=h2s,glial=enabled,
                    occupancy=[r.get("glial_receptor_occupancy",0.) for r in contexts],
                    nmda=[r["nmda_gain"] for r in contexts],
                    apical_current_l2=[float(c.pyr.last_i_fb.norm()) for c in core.moe_cortex.columns],
                    global_d_serine=core.life.xchem.l.d_serine))
    m,p=_budget_fixture()
    before=_owner_hash(m,p)
    args=_budget_args(m,p)
    shadow=admit_zonal_credit(m,p,torch.tensor([1.,0.,0.]),**args)
    assert _owner_hash(m,p)==before
    accepted=admit_zonal_credit(m,p,torch.tensor([1.,0.,0.]),**{**args,"apply":True})
    delayed=[]
    for delay in (0,1,5,20,100,1000):
        s=_syn(True);event=torch.tensor([1.,0.]);zero=torch.zeros(2)
        s.advance_time(1.,event,event,decay_weights=False,plasticity_enabled=True)
        for _ in range(delay):
            s.advance_time(1.,zero,zero,decay_weights=False,plasticity_enabled=True)
        control=copy.deepcopy(s);control.learn(zero,zero,zero,1.,da_phasic=0.)
        sham=copy.deepcopy(s);sham.eligibility.zero_();sham.learn(zero,zero,zero,1.,da_phasic=1.)
        w0=control.w_slow+control.w_fast
        row=dict(delay_ms=delay,eligibility_before=float(s.eligibility[0,0]),
                 sham_delta=float((sham.w_slow+sham.w_fast-w0)[0,0]))
        for da in (-1.,1.):
            trial=copy.deepcopy(s);trial.learn(zero,zero,zero,1.,da_phasic=da)
            row["positive_delta_vs_zero" if da>0 else "negative_delta_vs_zero"]=float((trial.w_slow+trial.w_fast-w0)[0,0])
        assert row["positive_delta_vs_zero"]>0>row["negative_delta_vs_zero"]
        assert row["sham_delta"]==0.
        delayed.append(row)
    mesh=CorticalSynapticMesh(1,3,seed=12,connections_per_source=3,learning_rate=.1)
    mesh.integrate(torch.ones(1,1,3),torch.ones(1),None,1)
    norm0=float(mesh.eligibility.norm())
    for i in range(2,7):
        mesh.integrate(torch.zeros(1,1,3),torch.ones(1),None,i)
    return dict(glial_factorial=glial,budget_shadow=shadow,budget_settlement=accepted,
                delayed_genesis=delayed,existing_mesh_trace_before_teaching=norm0,
                existing_mesh_trace_after_5_silent_ticks=float(mesh.eligibility.norm()),
                scope="native small CPU causal fixtures; no G3/GPU/generation claim; no default activation")

if __name__=="__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))

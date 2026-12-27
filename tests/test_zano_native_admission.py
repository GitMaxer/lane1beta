"""Issue #17 opt-in causal native owners; no checkpoint or G3 admission."""
import copy
import math
import random

import numpy as np
import pytest
import torch

from test_volume_h2s_nmda import _matched_core,_tick,_weights
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,export_runtime_tree,load_runtime_tree
from ziwago.cortex.mesh_metabolic_admission import admit_zonal_credit
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.physiology import OrganismPhysiology
from ziwago.organism.trainer_handoff import data_sha256


def _glial_arm(h2s,glial,ca=.8):
    core=_matched_core(h2s,3.)
    core.life.cfg.zano_glial_nmda_enabled=glial
    core.moe_cortex.columns[0].astrocyte.ca.fill_(ca)
    core.moe_cortex.columns[1].astrocyte.ca.zero_()
    return core


def test_native_glial_h2s_factorial_locality_and_single_headroom():
    arms={(h,g):_glial_arm(h,g) for h in (False,True) for g in (False,True)}
    base=arms[False,False]
    for core in arms.values():
        assert all(torch.equal(a,b) for a,b in zip(_weights(base),_weights(core)))
        _tick(core)
    gains={k:tuple(c._mod_ctx["nmda_gain"] for c in v.moe_cortex.columns) for k,v in arms.items()}
    assert gains[False,False][0]<gains[False,True][0]<gains[True,True][0]
    assert gains[False,False][0]<gains[True,False][0]<gains[True,True][0]
    assert len({v[1] for v in gains.values()})==1
    for k in ((False,True),(True,True)):
        core=arms[k];col=core.moe_cortex.columns[0]
        g=col._mod_ctx["glial_receptor_occupancy"]
        h=col._mod_ctx.get("h2s_receptor_occupancy",0.)
        assert g==pytest.approx(.4)
        assert col._mod_ctx["nmda_gain"]==core.life.xchem.nmda_gain(d_serine_override=min(2.,core.life.xchem.l.d_serine+.2*(h+(1-h)*g)))
        assert core.moe_cortex.columns[1]._mod_ctx["glial_receptor_occupancy"]==0.
        assert not torch.equal(col.pyr.last_i_fb,base.moe_cortex.columns[0].pyr.last_i_fb)
        assert torch.equal(core.moe_cortex.columns[1].pyr.last_i_fb,base.moe_cortex.columns[1].pyr.last_i_fb)
        assert core.life.xchem.l.d_serine==base.life.xchem.l.d_serine


def test_glial_sham_ablation_and_off_cleanup():
    a,b=_glial_arm(False,False,ca=0.),_glial_arm(False,True,ca=0.)
    _tick(a);_tick(b)
    for x,y in zip(a.moe_cortex.columns,b.moe_cortex.columns):
        assert x._mod_ctx["nmda_gain"]==y._mod_ctx["nmda_gain"]
        assert torch.equal(x.pyr.last_i_fb,y.pyr.last_i_fb)
    active=_glial_arm(True,True);active.chemistry_actuation_enabled=False;_tick(active)
    assert all("glial_receptor_occupancy" not in c._mod_ctx for c in active.moe_cortex.columns)
    c=_glial_arm(False,True);_tick(c);c.life.cfg.zano_glial_nmda_enabled=False;_tick(c)
    assert all("glial_receptor_occupancy" not in x._mod_ctx for x in c.moe_cortex.columns)


def test_glial_prior_owner_projects_dormant_decay_without_mutation():
    from test_v19_spiking_language import tiny_core
    from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
    from ziwago.cortex.spiking_language import SpikingLanguageLoop
    from ziwago.cortex.son_reflection import SONReflectiveColumn
    c=tiny_core()
    c.moe_cortex=SparselyGatedCorticalMoE(n_columns=3,neurons_per_column=32,n_in=64,seed=19,collect_telemetry=True)
    for col in c.moe_cortex.columns:
        col.pyr.cfg.stochastic=False
    c.spiking_language_loop=SpikingLanguageLoop(c.moe_cortex,seed=20)
    c.son_column=SONReflectiveColumn(n_son_neurons=32,n_observed_columns=3,d_vec=64,seed=19)
    c.chemistry=OrganismPhysiology(3)
    c.enable_integrated_organism(config=IntegrationConfig(zano_glial_nmda_enabled=True))
    c.learning_enabled=False;c.life.learning_enabled=False
    c.moe_cortex.columns[0].astrocyte.ca.fill_(.8)
    c.life.tick(c,torch.ones(64)*.3,route_lock_ids=[0,1])
    # Force subsequent actual ticks to the other two zones.
    for _ in range(3):c.life.tick(c,torch.ones(64)*.3,route_lock_ids=[1,2])
    col=c.moe_cortex.columns[0];astro=col.astrocyte
    raw=astro.ca.clone()
    gap=c.chemistry.tick-c.moe_cortex.column_last_active_tick[0]
    assert gap>0
    shadow=copy.deepcopy(astro);shadow.advance_idle(gap*float(col.pyr.cfg.dt))
    expected=float(shadow.ca.mean())*.5*float(c.chemistry.zone_atp[0])
    before=data_sha256(c.export_runtime_state())
    assert c.life._zano_glial_preflight(c)[0]==pytest.approx(expected)
    assert torch.equal(raw,astro.ca)
    assert data_sha256(c.export_runtime_state())==before


def test_invalid_glial_preflight_and_legacy_restore():
    c=_glial_arm(False,True);c.moe_cortex.columns[0].astrocyte.ca.fill_(float("nan"))
    old=data_sha256(c.export_runtime_state())
    with pytest.raises(ValueError,match="glial Ca"):
        c.life.tick(c,torch.ones(64)*.3,route_lock_ids=[0,1])
    assert c.life.torn_tick_report is None
    assert data_sha256(c.export_runtime_state())==old
    cfg=IntegrationConfig();on=IntegrationConfig(zano_glial_nmda_enabled=True)
    assert "zano_glial_nmda_enabled" not in vars(cfg)
    restored=load_runtime_tree(on,export_runtime_tree(cfg))
    assert not restored.zano_glial_nmda_enabled
    assert data_sha256(export_runtime_tree(restored))==data_sha256(export_runtime_tree(cfg))


def _budget_fixture():
    p=OrganismPhysiology(2)
    p.advance(torch.zeros(2,dtype=torch.float64))
    p.zone_atp.copy_(torch.tensor([.4,1.],dtype=p.zone_atp.dtype))
    p.s.lactate=float(p.zone_atp.mean())
    m=CorticalSynapticMesh(2,3,seed=17,connections_per_source=3,learning_rate=.1)
    m.integrate(torch.zeros(2,1,3),torch.ones(2),None,p.tick,capture_eligibility=True)
    m.zone_targets[0,0]=torch.tensor([0,1,2])
    m.zone_connection_weights[0,0]=torch.tensor([.2,.3,.5])
    m.eligibility.zero_();m.eligibility[0,0,0]=1.
    m.recurrent_eligibility.zero_()
    m.recurrent_eligibility[0,0]=1.
    m.recurrent_targets[0,0]=0
    return m,p


def _budget_args(m,p,apply=False):
    return dict(expected_tick=p.tick,expected_updates=m.total_updates,cost_per_unit=1.,
                prior_forecast=[.3/.95,0.],reserve_fraction=1.,apply=apply,dopamine=.5)


def _owner_hash(m,p):
    return data_sha256(export_runtime_tree(m)),data_sha256(export_runtime_tree(p))


def test_native_postprojection_budget_and_actual_payer_debit():
    m,p=_budget_fixture();before=_owner_hash(m,p)
    row=m.zone_connection_weights.clone();recurrent=m.recurrent_connection_weights.clone()
    load=p.zone_load.clone();inputs=copy.deepcopy(p.last_inputs)
    args=_budget_args(m,p)
    shadow=admit_zonal_credit(m,p,torch.tensor([1.,0.,0.]),**args)
    assert shadow["mode"]=="shadow" and _owner_hash(m,p)==before
    z=shadow["zones"][0]
    assert z["projected_l1"]==pytest.approx(.14545457,abs=1e-7)
    assert z["accepted_l1"]<=z["actual_debit"]<=z["budget"]+1e-14
    assert z["actual_debit"]==pytest.approx(.1,abs=1e-6)
    assert shadow["unassigned_recurrent_l1"]>0
    out=admit_zonal_credit(m,p,torch.tensor([1.,0.,0.]),**{**args,"apply":True})
    assert out["mode"]=="accepted" and m.total_updates==1
    change=float((row[0].double()-m.zone_connection_weights[0].double()).abs().sum())
    assert change==out["zones"][0]["accepted_l1"]
    assert .4-float(p.zone_atp[0])==out["zones"][0]["actual_debit"]
    assert float(p.zone_atp[1])==1.
    assert torch.equal(recurrent,m.recurrent_connection_weights)
    assert torch.equal(load,p.zone_load) and p.last_inputs==inputs
    assert p.s.lactate==float(p.zone_atp.mean())
    current=_owner_hash(m,p)
    with pytest.raises(ValueError,match="stale"):
        admit_zonal_credit(m,p,torch.tensor([1.,0.,0.]),**{**args,"apply":True})
    assert _owner_hash(m,p)==current


def test_native_budget_rejected_row_zero_debit_and_low_energy():
    m,p=_budget_fixture();m.eligibility.zero_();m.eligibility[0,0,0]=10.
    m.zone_connection_weights[0,0,2]=torch.nextafter(m.zone_connection_weights[0,0,2],torch.tensor(float("inf")))
    old=m.zone_connection_weights.clone()
    args=_budget_args(m,p,True)
    out=admit_zonal_credit(m,p,torch.tensor([-1.,0.,0.]),**args)
    assert out["zones"][0]["actual_debit"]==0.
    assert out["zones"][0]["eligible_projected_l1"]==0.
    assert torch.equal(m.zone_connection_weights,old)
    m,p=_budget_fixture();p.zone_atp[0]=.1;p.s.lactate=float(p.zone_atp.mean())
    before=m.zone_connection_weights.clone()
    out=admit_zonal_credit(m,p,torch.tensor([1.,0.,0.]),**_budget_args(m,p,True))
    assert out["zones"][0]["actual_debit"]==0.
    assert torch.equal(m.zone_connection_weights[0],before[0])


def test_native_budget_transaction_rollback(monkeypatch):
    m,p=_budget_fixture();before=_owner_hash(m,p)
    real=OrganismPhysiology._validate_owned_state;calls=0
    def fail_late(self):
        nonlocal calls
        calls+=1
        real(self)
        if calls==2:raise RuntimeError("fault after debit")
    monkeypatch.setattr(OrganismPhysiology,"_validate_owned_state",fail_late)
    with pytest.raises(RuntimeError,match="fault after debit"):
        admit_zonal_credit(m,p,torch.tensor([1.,0.,0.]),**_budget_args(m,p,True))
    assert _owner_hash(m,p)==before


def _syn(mode, width=2):
    syn=GenesisSynapse(width,width,USSynapseCfg(density=1.,eta=.1),seed=13)
    syn.externally_clocked=True
    syn.w_slow.fill_(.25);syn.w_fast.zero_()
    if mode:syn.enable_local_event_eligibility()
    return syn


def test_native_genesis_event_trace_before_teacher_and_late_pulse():
    base=_syn(False);active=_syn(True)
    event=torch.tensor([1.,0.])
    for syn in (base,active):
        syn.advance_time(1.,event,event,decay_weights=False,plasticity_enabled=True)
        for _ in range(5):syn.advance_time(1.,torch.zeros(2),torch.zeros(2),decay_weights=False,plasticity_enabled=True)
    assert torch.count_nonzero(base.eligibility)==0
    assert active.eligibility[0,0]>0
    assert torch.count_nonzero(active.eligibility)==1
    before=active.w_slow.clone()+active.w_fast.clone()
    arms={d:copy.deepcopy(active) for d in (-1.,0.,1.)}
    for d,syn in arms.items():
        trace=syn.eligibility.clone()
        syn.learn(torch.zeros(2),torch.zeros(2),torch.zeros(2),1.,da_phasic=d)
        assert torch.equal(syn.eligibility,trace)
    values={d:float((s.w_slow+s.w_fast)[0,0]-before[0,0]) for d,s in arms.items()}
    assert values[1.]>values[0.]>values[-1.]


def test_native_event_trace_no_cross_sample_sleep_and_restore():
    syn=_syn(True)
    syn.advance_time(1.,torch.tensor([[1.,0.],[0.,0.]]),
                     torch.tensor([[0.,0.],[1.,0.]]),decay_weights=False,plasticity_enabled=True)
    assert torch.count_nonzero(syn.eligibility)==0
    syn.advance_time(1.,torch.ones(2),torch.ones(2),decay_weights=False,plasticity_enabled=True,acquire_local_event=False)
    assert torch.count_nonzero(syn.eligibility)==0
    syn.advance_time(1.,torch.ones(2),torch.ones(2),decay_weights=False,plasticity_enabled=True)
    assert torch.count_nonzero(syn.eligibility)==4
    old=data_sha256(export_runtime_tree(syn))
    with pytest.raises(ValueError,match="batch mismatch"):
        syn.advance_time(1.,torch.ones(2,2),torch.ones(2),decay_weights=False,plasticity_enabled=True)
    assert data_sha256(export_runtime_tree(syn))==old
    legacy=_syn(False)
    restored=load_runtime_tree(syn,export_runtime_tree(legacy))
    assert not getattr(restored,"_local_event_eligibility",False)
    assert data_sha256(export_runtime_tree(restored))==data_sha256(export_runtime_tree(legacy))


def test_native_mesh_already_acquires_event_trace_before_credit():
    mesh=CorticalSynapticMesh(1,3,seed=12,connections_per_source=3,learning_rate=.1)
    mesh.integrate(torch.ones(1,1,3),torch.ones(1),None,1)
    before=mesh.eligibility.clone();assert torch.count_nonzero(before)>0
    for i in range(2,7):
        mesh.integrate(torch.zeros(1,1,3),torch.ones(1),None,i)
    torch.testing.assert_close(mesh.eligibility,before*(.85**5))
    m1,m2=copy.deepcopy(mesh),copy.deepcopy(mesh)
    w=mesh.zone_connection_weights.clone()
    credit=torch.tensor([1.,0.,0.])
    m1.learn(credit,dopamine=.5);m2.learn(-credit,dopamine=.5)
    assert not torch.equal(m1.zone_connection_weights,w)
    assert not torch.equal(m2.zone_connection_weights,w)


def test_glial_opt_in_atomic_tick_restores_mid_tick_failure(monkeypatch):
    from ziwago.organism.integrated import IntegratedOrganism
    c=_glial_arm(True,True)
    _tick(c)
    before=data_sha256(c.export_runtime_state())
    def fail(*_args,**_kwargs):
        raise RuntimeError("fault after glial preflight")
    monkeypatch.setattr(IntegratedOrganism,"_zano_coagonist_context",fail)
    with pytest.raises(RuntimeError,match="fault after glial preflight"):
        c.life.atomic_tick(c,torch.ones(64)*.3,route_lock_ids=[0,1])
    assert c.life.torn_tick_report is None
    assert data_sha256(c.export_runtime_state())==before


def test_genesis_event_mode_via_actual_column_physical_clock():
    from test_v19_spiking_language import tiny_core
    c=tiny_core()
    c.enable_integrated_organism()
    c.learning_enabled=True;c.life.learning_enabled=True
    # First physical tick sets external-clock ownership with teaching closed.
    c.life.tick(c,torch.ones(64)*.3,route_lock_ids=[0,1])
    col=c.moe_cortex.columns[0]
    syn=col.w_ff
    assert syn.externally_clocked and not bool(syn.eligibility.any())
    syn.enable_local_event_eligibility()
    syn.mask.fill_(True);syn.w_slow.fill_(.25)
    # Controlled threshold fixture, actual neuron emits (never mocked).
    col.pyr.theta.fill_(-100.);col.pyr.refr.zero_()
    c.life.training_active=True
    old=syn.eligibility.clone()
    out=c.life.tick(c,torch.ones(64)*.8,route_lock_ids=[0,1])
    assert int(c.chemistry.tick)==2 and c.life.torn_tick_report is None
    assert torch.count_nonzero(col._last_s)>0
    assert bool((syn.eligibility>old).any())
    assert bool(((syn.eligibility>=0)&(syn.eligibility<=1)).all())

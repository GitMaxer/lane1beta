"""Wave33 direct-owner and physical evidence regressions."""
from types import SimpleNamespace
import random

import numpy as np
import pytest
import torch

from test_v19_spiking_language import tiny_core
from ziwago.organism.integrated import IntegratedOrganism, IntegrationConfig
from ziwago.organism.trainer_handoff import data_sha256


def core_fixture():
    torch.manual_seed(19)
    random.seed(19)
    np.random.seed(19)
    c = tiny_core()
    c.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1,replay_capacity=1))
    c.life.training_active = True
    return c


def sha(c):
    return data_sha256(c.export_runtime_state())


def credit_fixture():
    c = core_fixture()
    out = c.life.tick(c,torch.ones(64)*.1)
    c.life.record_credit(c,torch.ones(64),out,.5)
    assert len(c.life.replay)==1
    return c,out


def test_bad_address_cannot_evict_cortical_credit_or_publish_meta():
    c,out = credit_fixture()
    l = c.life
    saved = sha(c)
    with pytest.raises(ValueError,match="hippocampal_address_state.ec"):
        l.record_credit(c,torch.ones(64),out,.5,store_hippocampus=True,
            language_episode={"query":torch.ones(64),"target_ids":[1],"key":"bad-address",
                              "hippocampal_address_state":{"ec":torch.ones(2)}})
    assert sha(c)==saved
    assert l.replay_evictions==0


@pytest.mark.parametrize("kind",["nan","wrong_width","negative_zone","duplicate_zone","nan_priority"])
def test_invalid_replay_admission_is_state_neutral(kind):
    c,out = credit_fixture()
    cue = torch.ones(64)
    if kind=="nan": cue[0] = float("nan")
    if kind=="wrong_width": cue = cue[:63]
    if kind=="negative_zone": out.active_expert_ids=[-1]
    if kind=="duplicate_zone": out.active_expert_ids=[0,0]
    if kind=="nan_priority": c.life._meta_replay_priority_for_credit=float("nan")
    saved=sha(c)
    with pytest.raises(ValueError):
        c.life.record_credit(c,cue,out,.3)
    assert sha(c)==saved and c.life.replay_evictions==0


def test_rejected_episode_still_records_valid_cortical_credit(monkeypatch):
    c,out=credit_fixture()
    monkeypatch.setattr(c.life.hippo,"store_episode",lambda *a,**k:False)
    assert not c.life.record_credit(c,torch.ones(64)*2,out,.25,store_hippocampus=True)
    assert c.life.replay_evictions==1
    assert torch.equal(c.life.replay[0]["cue"],torch.ones(64)*2)


@pytest.mark.parametrize("quality",[float("nan"),float("inf"),-1.,True])
def test_bad_training_reward_does_not_mutate_baseline(quality):
    c=core_fixture()
    before=sha(c)
    with pytest.raises(ValueError):
        c.life.training_reward(c,quality)
    assert sha(c)==before


def test_physiology_rejected_reward_does_not_publish_local_baseline(monkeypatch):
    c=core_fixture()
    before=sha(c)
    def reject(*args):
        raise ValueError("reward admission")
    monkeypatch.setattr(c.chemistry,"reward",reject)
    with pytest.raises(ValueError,match="reward admission"):
        c.life.training_reward(c,1.)
    assert sha(c)==before


@pytest.mark.parametrize("kind",["nan_atp","negative_atp","nan_da","overflow_cost"])
def test_invalid_dwell_physics_is_not_converted_to_planning_evidence(kind):
    c=core_fixture()
    if kind=="nan_atp": c.chemistry.zone_atp[0]=float("nan")
    if kind=="negative_atp": c.chemistry.zone_atp[0]=-.1
    if kind=="nan_da": c.chemistry.s.da_phasic=float("nan")
    if kind=="overflow_cost":
        c.life.cfg.dwell_cost_per_tick=1e308
        c.life.cfg.dwell_atp_reference=1e308
    before=sha(c)
    with pytest.raises(ValueError,match="dwell"):
        c.life.allocate_dwell_budget(c,.5,min_ticks=1)
    assert sha(c)==before


@pytest.mark.parametrize("kind",["nan_ca","nan_current","negative_ca","duplicate_zone","invalid_pump"])
def test_bad_load_receipt_does_not_poison_next_tick(kind):
    c,out=credit_fixture()
    col=c.moe_cortex.columns[out.active_expert_ids[0]]
    if kind=="nan_ca": col.pyr.ca.fill_(float("nan"))
    if kind=="nan_current": col.pyr.last_i_ff.fill_(float("nan"))
    if kind=="negative_ca": col.pyr.ca.fill_(-.1)
    if kind=="duplicate_zone": out.active_expert_ids=[0,0]
    if kind=="invalid_pump": col._mod_ctx["scco_ca_cost"]=-.1
    before=sha(c)
    with pytest.raises(ValueError,match="cortical"):
        c.life._observe_cortical_load(c,out)
    assert sha(c)==before


def test_finite_criticality_control_saturates_before_exp_overflow():
    with pytest.raises(ValueError,match="gain bounds"):
        IntegrationConfig(criticality_gain_max=float("inf"))
    c=core_fixture()
    c.life.cfg.criticality_gain_rate=1e308
    c.life.criticality={"available":True,"estimate":0.1}
    c.life._update_criticality_gain()
    assert c.life.criticality_gain==pytest.approx(.9+.1*1.5)
    assert c.life.criticality["gain"]==c.life.criticality_gain
    c.life.criticality={"available":True,"estimate":float("nan")}
    before=sha(c)
    with pytest.raises(ValueError,match="criticality"):
        c.life._update_criticality_gain()
    assert sha(c)==before


def frame(tick=3,q=1,o=0,m=0,active=(0,),source=None):
    if source is None:source=torch.full((1,32),-1,dtype=torch.int64)
    return SimpleNamespace(tick_id=tick,active_zone_ids=active,mesh_final_source=source,
        spikes_by_zone=torch.zeros(1,1,32),refractory_dwell_by_zone={0:{"tick_id":tick,
        "valid":True,"nonfinite_count":0,"batch_size":1,"qualifying_count":q,
        "other_supra_blocker_count":o,"metabolic_blocked_supra_count":m,"supra_count":q+o}})


def decision(frames,planned=1):
    return IntegratedOrganism._refractory_dwell_decision(frames=frames,enabled=True,
        adaptive_path=True,token_event=True,planned_ticks=planned,max_ticks=4,
        stop_reason="marginal_value_below_cost",phase="awake")


def test_continuation_does_not_admit_duplicate_or_missing_physical_evidence():
    assert decision([frame()])["allow"]
    assert not decision([frame(3),frame(3)],2)["allow"]
    assert not decision([frame(3),frame(5)],2)["allow"]
    assert not decision([frame(3)],2)["allow"]
    assert not decision([frame(active=(0,0))])["allow"]
    assert not decision([frame(q=2,o=-1)])["allow"]
    assert not decision([frame(q=1.5)])["allow"]
    assert not decision([frame(source=torch.tensor([[float("nan")]]))])["allow"]



def test_refractory_receipt_geometry_and_sentinel_fail_closed():
    assert not decision([frame(active=(0, 9))])["allow"]
    assert not decision([frame(source=torch.full((1,32),-3,dtype=torch.int64))])["allow"]
    empty = frame()
    empty.spikes_by_zone=torch.zeros(1,1,0)
    assert not decision([empty])["allow"]
    oversized=frame(q=33)
    assert not decision([oversized])["allow"]
    bad=frame()
    bad.refractory_dwell_by_zone[0]["cell_count"]=0
    assert not decision([bad])["allow"]


def test_mutable_replay_capacity_is_enforced_after_validation():
    c,out=credit_fixture()
    l=c.life
    l.cfg.replay_capacity=4
    for _ in range(3):l.record_credit(c,torch.ones(64),out,.5)
    assert len(l.replay)==4
    l.cfg.replay_capacity=2
    l.record_credit(c,torch.ones(64)*2,out,.5)
    assert len(l.replay)==2 and l.replay_evictions==3
    assert torch.equal(l.replay[-1]["cue"],torch.ones(64)*2)



def test_refractory_requires_actual_single_batch_and_stable_geometry():
    b=frame(source=torch.full((2,32),-1,dtype=torch.int64))
    b.spikes_by_zone=torch.zeros(1,2,32)
    assert not decision([b])["allow"]
    changed=frame(4,source=torch.full((1,64),-1,dtype=torch.int64))
    changed.spikes_by_zone=torch.zeros(1,1,64)
    assert not decision([frame(3),changed],2)["allow"]

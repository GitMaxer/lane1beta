"""Small actual Flat trainer pilot; never a default activation."""
import copy
import random
import numpy as np
import pytest
import torch

from test_v19_spiking_language import tiny_core
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import _PREDICTIONS
from ziwago.cortex.mesh_metabolic_admission import learn_native_token


def fixture(mode,seed=17):
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    core=tiny_core()
    cfg=IntegrationConfig(ticks_per_token=2,language_full_window=True,
                          zano_mesh_credit_mode=mode)
    core.enable_integrated_organism(cfg)
    # Controlled, real physical event generation in disposable fixture.
    for col in core.moe_cortex.columns:
        col.pyr.theta.fill_(-100.)
        col.pyr.refr.zero_()
        col.dendrite.w_syn.zero_()
        col.dendrite.alpha.zero_()
        col.w_ff.w_slow.fill_(.25)
        col.w_ff.w_fast.zero_()
        col.w_ff.mask.fill_(True)
        col.w_ff.enable_block_sparse=False
    return core


def test_actual_trainer_shadow_and_active_receipts():
    cases={}
    pair=TokenizedDialogPair("zano-trainer-pilot",[1,3],[1,2])
    for mode in ("off","shadow","active"):
        c=fixture(mode)
        report=c.train_wave_with_neuromodulator_reward([copy.deepcopy(pair)],training_modules=["spiking"])
        rows=report["pair_training_statuses"][0]["token_credit_receipts"]
        cases[mode]=(c,rows)
        assert [x["target_token_id"] for x in rows]==[1,2,c.eos_token_id]
    off,off_rows=cases["off"];shadow,sh_rows=cases["shadow"];active,act_rows=cases["active"]
    assert all("zano_mesh_budget" not in r for r in off_rows)
    assert all("zano_mesh_budget" in r for r in sh_rows+act_rows)
    for a,b in zip(off_rows,sh_rows):
        assert {k:v for k,v in b.items() if k!="zano_mesh_budget"}==a
    assert torch.equal(off.chemistry.zone_atp,shadow.chemistry.zone_atp)
    assert torch.equal(off.moe_cortex.synaptic_mesh.zone_connection_weights,shadow.moe_cortex.synaptic_mesh.zone_connection_weights)
    debit=[]
    for r in act_rows:
        z=r["zano_mesh_budget"]
        assert z["target_token_id"]==r["target_token_id"]
        assert set(z["credit_ticks"])<=set(z["forward_ticks"])
        if z["mode"]=="accepted":
            assert not z["recurrent_committed"]
            assert all(p["cost"]<=p["actual_debit"]<=p["budget"]+1e-14 for p in z["zones"])
            debit.append(z["actual_zonal_debit"])
    assert debit and sum(debit)>0


def test_after_settlement_failure_rolls_back_credit(monkeypatch):
    from ziwago.cortex import spiking_language as sl
    c=fixture("active")
    c.life.training_active=True
    # Use the same live forward entry point the trainer uses, with registered
    # vocabulary and a fresh native prediction receipt.
    loop=c.spiking_language_loop
    loop.ensure_tokens(sorted(c._id_to_token_raw))
    q=torch.ones(64)
    parts,out,_,ids=c._language_token_components(q,[],0,cortical_learning=True,
          hippocampal_learning=False)
    assert _PREDICTIONS.get(loop) is not None
    before=data_sha256(c.export_runtime_state())
    before_updates=c.moe_cortex.synaptic_mesh.total_updates
    def fail(*a,**kw):
        assert c.moe_cortex.synaptic_mesh.total_updates>before_updates
        raise RuntimeError("fault after native Mesh settlement")
    monkeypatch.setattr(sl,"_update_projector",fail)
    with pytest.raises(RuntimeError,match="fault after native Mesh settlement"):
        learn_native_token(c,out,1,ids,task_modulation=c._language_learning_gain(),
                           modulators=c.modulator_bundle())
    assert data_sha256(c.export_runtime_state())==before
    assert _PREDICTIONS.get(loop) is None and out._credit_used
    with pytest.raises(ValueError,match="exact current prediction"):
        learn_native_token(c,out,1,ids,task_modulation=c._language_learning_gain(),
                           modulators=c.modulator_bundle())


def test_default_config_absent_and_legacy_restore_resets_mode():
    from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
    off=IntegrationConfig();on=IntegrationConfig(zano_mesh_credit_mode="active")
    assert all(k not in vars(off) for k in ("zano_mesh_credit_mode","zano_mesh_credit_reserve","zano_mesh_credit_cost"))
    o=load_runtime_tree(on,export_runtime_tree(off))
    assert o.zano_mesh_credit_mode=="off"
    assert data_sha256(export_runtime_tree(o))==data_sha256(export_runtime_tree(off))


def test_budget_provenance_reaches_native_replay_and_rejects_spoof(monkeypatch):
    core=fixture("active")
    real=core.life.record_credit
    seen=[]
    def receive(owner,cue,out,loss,**kwargs):
        receipt=kwargs["learning_receipt"]
        assert receipt["zano_mesh_budget"]["target_token_id"]==receipt["target_token_id"]
        bad=copy.deepcopy(receipt)
        bad["zano_mesh_budget"]["target_token_id"]+=1
        before=data_sha256(owner.export_runtime_state())
        with pytest.raises(ValueError,match="ZANO budget receipt"):
            real(owner,cue,out,loss,**{**kwargs,"learning_receipt":bad})
        assert data_sha256(owner.export_runtime_state())==before
        seen.append(copy.deepcopy(receipt))
        return real(owner,cue,out,loss,**kwargs)
    # Override on instance solely for the test; functions are not serialized.
    monkeypatch.setattr(core.life,"record_credit",receive)
    report=core.train_wave_with_neuromodulator_reward(
        [TokenizedDialogPair("zano-replay",[1,3],[1,2])],
        training_modules=["spiking","hippocampus"])
    assert seen
    assert report["pair_training_statuses"][0]["token_credit_receipts"]==seen
    assert all("zano_mesh_budget" in row["learning_receipt"] for row in core.life.replay)


def test_matched_zonal_only_control_has_no_debit_and_withholds_recurrent():
    from test_zano_native_admission import _budget_fixture,_budget_args
    from ziwago.cortex.mesh_metabolic_admission import admit_zonal_credit
    m,p=_budget_fixture()
    recurrent=m.recurrent_connection_weights.clone()
    pool=p.zone_atp.clone()
    r=admit_zonal_credit(m,p,torch.tensor([1.,0.,0.]),**_budget_args(m,p,True),unbudgeted_control=True)
    assert r["mode"]=="control"
    assert r["zones"][0]["accepted_l1"]>r["zones"][0]["budget"]
    assert r["zones"][0]["actual_debit"]==0.
    assert torch.equal(p.zone_atp,pool) and torch.equal(m.recurrent_connection_weights,recurrent)

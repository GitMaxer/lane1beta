"""Actual native pre-pair and adaptive budget ATP admission."""
import pytest
import torch

from test_v19_spiking_language import tiny_core,TokenizedDialogPair
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trainer_handoff import data_sha256


def configured(enabled=True):
    c=tiny_core()
    c.enable_integrated_organism(config=IntegrationConfig(
        ticks_per_token=4,dual_hippocampus_enabled=False))
    c.chemistry_actuation_enabled=enabled
    return c


def sha(c):
    return data_sha256(c.export_runtime_state())


@pytest.mark.parametrize("atp",[torch.tensor([.1,1.1],dtype=torch.float64),
                               torch.tensor([-.1,1.3],dtype=torch.float64),
                               torch.tensor([[.6,.6]],dtype=torch.float64),
                               torch.tensor([.6],dtype=torch.float64)])
def test_fraction_pool_cannot_hide_bad_zone_behind_admissible_mean(atp):
    c=configured()
    c.chemistry.zone_atp=atp.clone()
    assert 0.<float(atp.mean())<1.
    before=sha(c)
    for reader in (c.chemistry.f_mod,c.chemistry.bundle,
                   lambda:c.chemistry.advance(torch.zeros(2),dt_ms=0.),
                   c._language_learning_gain):
        with pytest.raises(ValueError,match="zone_atp"):
            reader()
        assert sha(c)==before


@pytest.mark.parametrize("enabled",[True,False])
def test_invalid_zonal_atp_rejects_real_public_pair_before_any_vocabulary_write(enabled):
    c=configured(enabled)
    c.chemistry.zone_atp[:]=torch.tensor([.1,1.1],dtype=torch.float64)
    assert c.dendritic_plateau_readout.col_to_tok==[]
    before=sha(c)
    pair=TokenizedDialogPair("native_ATP_fixture",[1],[3,4],1.)
    with pytest.raises(ValueError,match="zone_atp"):
        c.train_wave_with_neuromodulator_reward([pair],training_modules={"dendritic"})
    assert c.chemistry.tick==0
    assert c.dendritic_plateau_readout.col_to_tok==[]
    assert sha(c)==before


@pytest.mark.parametrize("enabled",[True,False])
def test_invalid_zonal_atp_rejects_native_dwell_before_planning(enabled):
    c=configured(enabled)
    c.chemistry.zone_atp[:]=torch.tensor([.1,1.1],dtype=torch.float64)
    before=sha(c)
    with pytest.raises(ValueError,match="dwell.*zone_atp"):
        c.life.allocate_dwell_budget(c,.5)
    assert sha(c)==before


def test_ablation_even_with_valid_historical_bundle_checks_current_owned_atp():
    c=configured(False)
    old=c.chemistry.bundle()
    c.chemistry.zone_atp[:]=torch.tensor([.1,1.1],dtype=torch.float64)
    before=sha(c)
    with pytest.raises(ValueError,match="zone_atp"):
        c.life.modulator_bundle(c,old)
    assert sha(c)==before


@pytest.mark.parametrize("enabled",[True,False])
def test_valid_heterogeneous_pool_keeps_high_zone_open_and_low_zone_closed(enabled):
    c=configured(enabled)
    c.chemistry.zone_atp[:]=torch.tensor([.1,1.],dtype=torch.float64)
    c.life.training_active=True
    assert c._language_learning_gain()>0.
    assert c.life.allocate_dwell_budget(c,.5)["atp_mean"]==.55
    out=c.life.tick(c,torch.ones(64)*.2,route_lock_ids=[0,1])
    assert set(out.active_expert_ids)=={0,1}
    assert c.life.last_tick["zone_learning_enabled"]==[False,True]
    assert c.life.last_tick["zone_f_mod"][0]==0.
    assert c.life.last_tick["zone_f_mod"][1]>0.
    for cid,expected in [(0,False),(1,True)]:
        assert c.moe_cortex.columns[cid].dendrite.last_somatic_fep_error_available==expected

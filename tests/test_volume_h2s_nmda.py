"""Experimental zonal H2S/NMDA causal path, disabled by default."""
import random
import numpy as np
import pytest
import torch
from test_v19_spiking_language import tiny_core
from ziwago.chemistry.agents import ExtendedChemistry
from ziwago.chemistry.volume import VolumeTransmission
from ziwago.organism.integrated import IntegrationConfig


def test_local_coagonist_is_bounded_and_does_not_mutate_global_pool():
    c=ExtendedChemistry();before=vars(c.l).copy()
    base=c.nmda_gain();assert c.nmda_gain(d_serine_override=c.l.d_serine)==base
    high=c.nmda_gain(d_serine_override=min(2.,c.l.d_serine+.2))
    assert 0.1<=base<high<=2.
    assert vars(c.l)==before
    for bad in (float('nan'),-1.,2.01,True):
        with pytest.raises(ValueError):c.nmda_gain(d_serine_override=bad)


def test_zone_occupancy_uses_local_reservoir_not_other_zones_or_batch_average():
    v=VolumeTransmission(8);v.h2s[:4]=3.;before=v.h2s.clone()
    assert v.cortical_h2s_occupancies(2,4)==(.75,0.)
    assert torch.equal(v.h2s,before)
    v.h2s=torch.stack([before,before])
    with pytest.raises(ValueError,match='one full-volume trajectory'):
        v.cortical_h2s_occupancies(2,4)
    v.h2s=before.clone();v.h2s[0]=-0.1
    with pytest.raises(ValueError,match='finite and nonnegative'):
        v.cortical_h2s_occupancies(2,4)


def _matched_core(enabled,level):
    torch.manual_seed(17);random.seed(17);np.random.seed(17)
    core=tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(volume_h2s_nmda_enabled=enabled))
    core.learning_enabled=False;core.life.learning_enabled=False
    core.life.broadcast.fill_(1.)
    core.life.volume.h2s[:32]=level
    for col in core.moe_cortex.columns:
        # Controlled positive feedback input to the *actual* apical pathway.
        col.w_fb.w_slow.fill_(.25);col.w_fb.w_fast.zero_();col.w_fb.mask.fill_(True)
        col.w_fb.enable_block_sparse=False
    return core


def _weights(core):
    return [t.detach().clone() for col in core.moe_cortex.columns
            for syn in (col.w_ff,col.w_fb,col.w_rec) for t in (syn.w_slow,syn.w_fast)]


def _tick(core):
    before=_weights(core)
    core.life.tick(core,torch.ones(64)*.3,route_lock_ids=[0,1])
    assert all(torch.equal(a,b) for a,b in zip(before,_weights(core)))


def test_native_local_h2s_changes_apical_current_with_fixed_weights_and_prior_tick_field():
    baseline=_matched_core(False,3.);_tick(baseline)
    active=_matched_core(True,3.)
    assert all(torch.equal(a,b) for a,b in zip(_weights(baseline),_weights(active)))
    _tick(active)
    bc=baseline.moe_cortex.columns;ac=active.moe_cortex.columns
    assert ac[0]._mod_ctx['h2s_receptor_occupancy']==.75
    assert ac[1]._mod_ctx['h2s_receptor_occupancy']==0.
    assert ac[0]._mod_ctx['nmda_gain']>bc[0]._mod_ctx['nmda_gain']
    assert ac[1]._mod_ctx['nmda_gain']==bc[1]._mod_ctx['nmda_gain']
    assert not torch.equal(ac[0].pyr.last_i_fb,bc[0].pyr.last_i_fb)
    assert torch.count_nonzero(ac[0].pyr.last_i_fb)>0
    report=active.life._volume_telemetry(active)['field_consumers']['volume_h2s']
    assert report['connected'] and report['applied_context_available']
    assert report['applied_occupancy_by_zone']==[.75,0.]
    # Turning the feature off replaces context, removing the previous command.
    active.life.cfg.volume_h2s_nmda_enabled=False
    _tick(active)
    assert all('h2s_receptor_occupancy' not in col._mod_ctx for col in ac)
    assert not active.life._volume_telemetry(active)['field_consumers']['volume_h2s']['connected']


def test_default_off_ignores_h2s_reservoir_and_ablation_blocks_opt_in():
    low=_matched_core(False,0.);_tick(low)
    high=_matched_core(False,3.);_tick(high)
    for a,b in zip(low.moe_cortex.columns,high.moe_cortex.columns):
        assert a._mod_ctx['nmda_gain']==b._mod_ctx['nmda_gain']
        assert torch.equal(a.pyr.last_i_fb,b.pyr.last_i_fb)
    active=_matched_core(True,3.);active.chemistry_actuation_enabled=False;_tick(active)
    assert all('h2s_receptor_occupancy' not in col._mod_ctx for col in active.moe_cortex.columns)
    assert not active.life._volume_telemetry(active)['field_consumers']['volume_h2s']['connected']


def test_bad_local_vector_rejected_before_cortical_clock_advance():
    core=_matched_core(False,0.);cortex=core.moe_cortex;tick=cortex.global_clock_tick
    ctx={'tick':tick+1,'zone_atp':torch.ones(2),'zone_ado':torch.zeros(2),
         'zone_nmda_gain':(1.0,1.1), 'zone_h2s_occupancy':(0.,2.),
         'p_release':1.,'is_sleep_tick':False,'learning_enabled':False}
    with pytest.raises(ValueError,match='zone_h2s_occupancy'):
        cortex.step(torch.ones(64),learn=False,organism_context=ctx)
    assert cortex.global_clock_tick==tick


def test_default_config_is_legacy_compatible_and_opt_in_is_distinct():
    from dataclasses import replace
    from ziwago.cortex.moe_cortex import export_runtime_tree, load_runtime_tree
    from ziwago.organism.trainer_handoff import data_sha256
    off = IntegrationConfig()
    on = IntegrationConfig(volume_h2s_nmda_enabled=True)
    assert "volume_h2s_nmda_enabled" not in vars(off)
    assert off.volume_h2s_nmda_enabled is False and on.volume_h2s_nmda_enabled is True
    assert off != on
    assert replace(on).volume_h2s_nmda_enabled is True
    snapshot = export_runtime_tree(off)
    assert "volume_h2s_nmda_enabled" not in snapshot["attributes"]
    restored = load_runtime_tree(on, snapshot)
    assert restored.volume_h2s_nmda_enabled is False
    assert data_sha256(export_runtime_tree(restored)) == data_sha256(snapshot)


@pytest.mark.parametrize("bad", ["field", "coagonist"])
def test_h2s_preflight_is_state_neutral_before_physical_tick(bad):
    from ziwago.organism.trainer_handoff import data_sha256
    core = _matched_core(True, 3.)
    if bad == "field":
        core.life.volume.h2s[0] = float("nan")
    else:
        core.life.xchem.l.d_serine = float("nan")
    before = data_sha256(core.export_runtime_state())
    with pytest.raises(ValueError, match="H2S"):
        core.life.tick(core, torch.ones(64)*.3, route_lock_ids=[0,1])
    assert core.life.torn_tick_report is None
    assert data_sha256(core.export_runtime_state()) == before

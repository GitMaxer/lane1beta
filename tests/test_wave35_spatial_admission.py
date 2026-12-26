"""Malformed spatial geometry must be rejected before the first physical tick."""
import pytest
import torch
from test_v19_spiking_language import tiny_core
from ziwago.organism.trainer_handoff import data_sha256


@pytest.mark.parametrize('bad',['target_dtype','recurrent_dtype','recurrent_shape','fanout','l5_duplicate','fractional_count','float_count','nan_gradient','pyr_count','lfp_count'])
def test_spatial_preflight_does_not_consume_physical_tick_or_redirect_deep_signal(bad):
    c=tiny_core();c.enable_integrated_organism();m=c.moe_cortex.synaptic_mesh
    # Warm the contract cache before introducing each defect.
    c.life._validate_spatial_contract_cached(c)
    if bad=='target_dtype':m.zone_targets=m.zone_targets.float()
    if bad=='recurrent_dtype':m.recurrent_targets=m.recurrent_targets.float()
    if bad=='recurrent_shape':
        m.recurrent_targets=m.recurrent_targets.flatten();m.recurrent_connection_weights=m.recurrent_connection_weights.flatten();m.recurrent_eligibility=m.recurrent_eligibility.flatten()
    if bad=='fanout':m.connections_per_source+=1
    if bad=='l5_duplicate':c.moe_cortex.columns[0].l5_idx[1]=c.moe_cortex.columns[0].l5_idx[0]
    if bad=='fractional_count':c.moe_cortex.n_columns=float(c.moe_cortex.n_columns)+.5
    if bad=='float_count':c.moe_cortex.n_columns=float(c.moe_cortex.n_columns)
    if bad=='nan_gradient':c.moe_cortex.columns[0].zcfg.g=float('nan')
    if bad=='pyr_count':c.moe_cortex.columns[0].pyr.n=float(c.moe_cortex.columns[0].pyr.n)
    if bad=='lfp_count':c.moe_cortex.columns[0].lfp.n=float(c.moe_cortex.columns[0].lfp.n)
    before=data_sha256(c.export_runtime_state())
    with pytest.raises(ValueError,match='spatial contract'):
        c.life.tick(c,torch.ones(64)*.1)
    assert c.chemistry.tick==0 and c.moe_cortex.global_clock_tick==0
    assert c.life.torn_tick_report is None
    assert data_sha256(c.export_runtime_state())==before


@pytest.mark.parametrize('bad',['future','fractional','missing','load_nan','calcium_negative','scalar_nan','error_nan'])
def test_previous_metabolic_admission_is_state_neutral(bad):
    c=tiny_core();c.enable_integrated_organism();l=c.life
    if bad=='future':l.previous_load_tick=c.chemistry.tick+1
    if bad=='fractional':l.previous_load_tick=.5
    if bad=='missing':del l.previous_load_tick
    if bad=='load_nan':l.previous_load[0]=float('nan')
    if bad=='calcium_negative':l.previous_ca_by_zone[0]=-.1
    if bad=='scalar_nan':l.previous_ca=float('nan')
    if bad=='error_nan':l.previous_error=float('nan')
    before=data_sha256(c.export_runtime_state())
    with pytest.raises(ValueError,match='previous metabolic'):
        l.tick(c,torch.ones(64)*.1)
    assert c.chemistry.tick==0 and l.torn_tick_report is None
    assert before==data_sha256(c.export_runtime_state())

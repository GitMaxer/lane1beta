"""Independent R16 artifacts: equal-geometry rollback and callback overhead."""
from tools.probes.nightlab_round17_staged_replication import (same_geometry_wrong_slot,mesh_rollback_out_of_contract,
    actual_fixture,actual_trial_overhead,dig)
from tools.probes.nightlab_round16_staged_provenance import prior_module
from ziwago.organism import trainer_handoff as handoff


def test_legacy_same_geometry_wrong_destination_corrupts_two_real_cortical_owners():
    prior=same_geometry_wrong_slot(prior_module()); current=same_geometry_wrong_slot(handoff)
    assert prior['status']=='REJECTED' and not prior['raw_restored']
    assert prior['after_slots']['cortex/0']==prior['installed_sha']!=prior['original_slots']['cortex/0']
    assert prior['after_slots']['cortex/1']==prior['original_slots']['cortex/0']!=prior['original_slots']['cortex/1']
    assert prior['after_slots']['mesh']==prior['original_slots']['mesh']
    assert current['status']=='REJECTED' and current['raw_restored']
    assert current['after_slots']==current['original_slots']


def test_mesh_payload_exact_restore_and_non_slot_failure_precedence():
    okay=mesh_rollback_out_of_contract(handoff);bad=mesh_rollback_out_of_contract(handoff,True)
    assert okay['raw_restored'] and 'artifact changed' in okay['error']
    assert not bad['raw_restored'] and 'Original stage state not restored' in bad['error']
    for r in (okay,bad):assert r['after_mesh']==r['original_mesh']!=r['installed_mesh']
    assert bad['retained_pressure']==.31


def test_artifact_data_identity_not_python_reference_identity():
    c,p,e,b=actual_fixture('decoder_sll');anchor=dig(c);pin=handoff.data_sha256(b)
    # A transient mutation restored inside the context is not a lasting
    # artifact drift. Test the explicitly documented boundary-only contract.
    with handoff.stage_module(c,e,b,disposable=True):
        value=b['reported_pretrain_seconds'];b['reported_pretrain_seconds']=value*2
        assert handoff.data_sha256(b)!=pin
        b['reported_pretrain_seconds']=value
        b['weights']['w_projector']=b['weights']['w_projector'].clone()
        assert handoff.data_sha256(b)==pin
    assert dig(c)==anchor


def test_actual_pin_hashing_does_not_overlap_measured_warmup_callback():
    r=actual_trial_overhead()
    assert r['actual_warmup_ticks']==[1,2] and r['pin_overlap_with_physical_warm_callbacks_seconds']==0
    assert r['actual_pins_calls']>2 and r['raw_restored']
    assert r['reported_warm_wall_seconds']>=r['warm_callback_seconds']

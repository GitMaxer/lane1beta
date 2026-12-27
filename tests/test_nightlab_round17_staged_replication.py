"""Independent R16 artifacts: equal-geometry rollback and callback overhead."""
from nightlab_handoff_fixtures import (same_geometry_wrong_slot,mesh_rollback_out_of_contract,actual_fixture,dig)
from ziwago.organism import trainer_handoff as handoff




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




def test_same_geometry_wrong_destination_restores_both_cortical_owners():
    current=same_geometry_wrong_slot(handoff)
    assert current['status']=='REJECTED' and current['raw_restored']
    assert current['after_slots']==current['original_slots']
    assert current['installed_sha']!=current['original_slots']['cortex/0']

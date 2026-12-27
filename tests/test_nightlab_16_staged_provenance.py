"""Actual native disposable module stage artifact provenance regressions."""
import pytest
import torch

from test_wave39_native_handoff import native_fixture
from ziwago.organism import trainer_handoff as handoff
from tools.probes.nightlab_round16_staged_provenance import adversarial,direct_slot_drift,mutate


@pytest.mark.parametrize('phase,kind,calls,warmups',[
    ('baseline','payload',1,0),
    ('endpoint','payload',4,0),
    ('final_endpoint','payload',10,2),
    ('warmup','payload',6,1),
    ('warmup','cost_rule',6,1),
    ('endpoint','plan',4,0),
])
def test_actual_native_rehashed_artifact_drift_rejects_and_restores(phase,kind,calls,warmups):
    r=adversarial(handoff,phase,kind)
    assert r['status']=='REJECTED' and 'artifact changed' in r['error']
    assert r['report'] is None and r['mutations']==1
    assert len(r['actual_native_probe_rows'])==calls and r['warmup_calls']==warmups
    assert r['raw_restored'] and r['original_sha']==r['restored_sha']
    if phase=='baseline':assert r['actual_version_delta']==0


def test_direct_stage_slot_address_drift_restores_pinned_real_owner():
    r=direct_slot_drift(handoff)
    assert r['status']=='REJECTED' and 'artifact changed' in r['error']
    assert r['raw_restored'] and r['owner_payload']==r['original_payload']


@pytest.mark.parametrize('kind',['payload','unsupported','deleted_slot','changed_slot'])
def test_direct_stage_artifact_drift_restores_original_even_after_body_error(kind):
    c,p,e,b=native_fixture();original=handoff.data_sha256(c.export_runtime_state())
    with pytest.raises(handoff.HandoffError,match='artifact changed'):
        with handoff.stage_module(c,e,b,disposable=True) as staged:
            if kind=='payload':mutate(handoff,e,b,'payload')
            elif kind=='unsupported':b['weights']['bad']=object()
            elif kind=='deleted_slot':del e['slot_id']
            else:e['slot_id']='mesh'
            # The original body exception should not circumvent rollback/audit.
            raise RuntimeError('fixture body exception')
    assert handoff.data_sha256(c.export_runtime_state())==original


def test_direct_stage_receipt_binds_actual_installed_payload_and_full_artifacts():
    c,p,e,b=native_fixture();original=handoff.data_sha256(c.export_runtime_state())
    with handoff.stage_module(c,e,b,disposable=True) as receipt:
        assert receipt['candidate_payload_sha256']==handoff.data_sha256({'w_projector':c.spiking_language_loop.w_projector})
        assert receipt['source_export_sha256']==handoff.data_sha256(e)
        assert receipt['candidate_artifact_sha256']==handoff.data_sha256(b)
    assert handoff.data_sha256(c.export_runtime_state())==original


def test_normalized_candidate_report_uses_actual_staged_payload_provenance():
    from test_wave39_native_handoff import probe,warmup
    c,p,e,b=native_fixture();original=handoff.data_sha256(c.export_runtime_state())
    r=handoff.run_staged_trial(c,e,b,p,probe=probe,advance_warmup=warmup,
                             evaluation_dataset_sha256=p['dataset_sha256'],disposable=True)
    assert r['status']=='PASS_STAGED_GATES' and r['original_stage_state_restored']
    assert r['candidate_payload_sha256']==r['stage']['candidate_payload_sha256']==b['payload_sha256']
    assert r['candidate_artifact_sha256']==r['stage']['candidate_artifact_sha256']==handoff.data_sha256(b)
    assert r['source_export_sha256']==r['stage']['source_export_sha256']==handoff.data_sha256(e)
    assert handoff.data_sha256(c.export_runtime_state())==original


def test_artifact_drift_does_not_mask_actual_non_slot_rollback_failure():
    c,p,e,b=native_fixture();original=handoff.data_sha256(c.export_runtime_state())
    original_payload=handoff.data_sha256(e['base_weights'])
    with pytest.raises(handoff.HandoffError,match='Original stage state not restored'):
        with handoff.stage_module(c,e,b,disposable=True):
            # Deliberately violate the caller's rollback-safe evaluation
            # contract; report the actual non-slot failure, not only artifact drift.
            c.chemistry.tick += 1
            e['slot_id']='mesh'
    assert handoff.data_sha256({'w_projector':c.spiking_language_loop.w_projector})==original_payload
    assert handoff.data_sha256(c.export_runtime_state())!=original


def test_actual_cost_gate_without_manifest_drift_still_rejects():
    r=adversarial(handoff,'never','cost_rule')
    assert r['status']=='REJECTED_STAGED_GATES' and r['report']['x_ticks']==1
    assert not r['report']['cost_gate_pass'] and r['mutations']==0 and r['raw_restored']

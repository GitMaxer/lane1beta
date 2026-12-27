"""Actual native staged read attribution retains admitted input identities."""
from tools.probes.nightlab_round16_attribution_identity import (
    stage_trial,acceptance_trial,fixture,read,acceptance_plan)
from ziwago.organism.trainer_handoff import data_sha256,HandoffError
from ziwago.organism.trace_acceptance import run_trace_attribution
import pytest


def test_native_stage_rejects_rehashed_valid_candidate_between_arms():
    r=stage_trial('swap')
    assert not r['outcome']['accepted']
    assert 'identity changed' in r['outcome']['error']
    assert len(r['seen'])==2 # do not execute cortex/mesh or full for different bundle
    assert r['seen'][1]['projector_sha']==r['admitted_projector_sha']
    assert r['current_bundle_sha']==r['alternate_bundle_sha']
    assert r['raw_anchor']==r['raw_restored'] and r['rng_restored']


def test_final_callback_unrehased_payload_mutation_refused():
    r=stage_trial('last_payload')
    assert not r['outcome']['accepted']
    assert 'content changed' in r['outcome']['error']
    assert len(r['seen'])==4
    assert r['current_bundle_sha']==r['admitted_bundle_sha']
    assert r['raw_anchor']==r['raw_restored'] and r['rng_restored']


def test_normal_native_stage_remains_matched_four_arms():
    r=stage_trial('normal')
    assert r['outcome']['accepted']
    assert len(r['seen'])==4
    assert r['seen'][1]['projector_sha']==r['admitted_projector_sha']==r['seen'][3]['projector_sha']
    assert r['seen'][0]['projector_sha']==r['seen'][2]['projector_sha']
    assert r['seen'][0]['physical_sha']==r['seen'][2]['physical_sha']
    assert r['seen'][1]['physical_sha']==r['seen'][3]['physical_sha']
    assert r['raw_anchor']==r['raw_restored'] and r['rng_restored']


def test_trace_wrapper_never_labels_mixed_arms_with_replacement_bundle():
    r=acceptance_trial('swap')
    assert not r['outcome']['accepted']
    assert 'identity changed' in r['outcome']['error']
    assert len(r['seen'])==12
    assert r['raw_anchor']==r['raw_restored'] and r['rng_restored']


def test_trace_wrapper_rejects_mutated_surrogate_rows_after_native_rollback():
    r=acceptance_trial('low_mutation')
    assert not r['outcome']['accepted']
    assert 'Low-fidelity evidence changed' in r['outcome']['error']
    assert len(r['seen'])==24
    assert r['admitted_low_sha']!=r['current_low_sha']
    assert r['raw_anchor']==r['raw_restored'] and r['rng_restored']


def test_bad_surrogate_inventory_rejected_before_any_native_callback():
    core,source,candidate,_=fixture();p=acceptance_plan(core)
    before=data_sha256(core.export_runtime_state());seen=[]
    def forbidden(*args):seen.append(True);raise AssertionError('not admitted')
    with pytest.raises(HandoffError,match='case rows'):
        run_trace_attribution(core,source,candidate,p,probe=forbidden,advance_warmup=forbidden,
            expected_plan_sha256=data_sha256(p),evaluation_dataset_sha256=p['dataset_sha256'],
            low_fidelity={'anchor':{},'candidate':{}},disposable=True)
    assert not seen and data_sha256(core.export_runtime_state())==before


def test_low_fidelity_denominator_mismatch_rejected_before_native_callback():
    core,source,candidate,_=fixture();p=acceptance_plan(core)
    before=data_sha256(core.export_runtime_state());seen=[]
    def forbidden(*args):seen.append(True);raise AssertionError('not admitted')
    with pytest.raises(HandoffError,match='denominator mismatch'):
        run_trace_attribution(core,source,candidate,p,probe=forbidden,advance_warmup=forbidden,
            expected_plan_sha256=data_sha256(p),evaluation_dataset_sha256=p['dataset_sha256'],
            low_fidelity={'anchor':{'held':{'loss':1.,'positions':1}},
                          'candidate':{'held':{'loss':1.,'positions':2}}},disposable=True)
    assert not seen and data_sha256(core.export_runtime_state())==before

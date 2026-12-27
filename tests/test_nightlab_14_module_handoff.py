"""Actual native staged module manifest and storage guard regressions."""
import copy
import pytest
import torch

from test_v19_spiking_language import tiny_core
from test_trainer_handoff import make_plan
from test_wave39_native_handoff import native_fixture,probe,warmup
from ziwago.organism.trainer_handoff import (
    HandoffError,data_sha256,export_module,make_candidate,run_staged_trial,
    verify_original,stage_module,_require_disjoint_owner_storage,validate_candidate)


def candidate(e,weights,ids=None):
    return make_candidate(e,weights,learning_rule_id='bptt-v1',
                          live_refinement_mode='chemistry_gain_only',
                          pretrain_seconds=10.,training_case_ids=ids or ['fit-0'])


@pytest.mark.parametrize('bad',['topology','binding_slice','fit','corridors'])
def test_rehashed_export_cannot_contradict_receiver_or_independent_plan(bad):
    c,p,e,can=native_fixture();owner=c.spiking_language_loop.w_projector
    before=data_sha256(c.export_runtime_state());version=owner._version
    e=copy.deepcopy(e);ids=['fit-0']
    if bad=='topology':e['organism']['topology']['columns']=999
    elif bad=='binding_slice':e['binding_slice']=[0,2]
    elif bad=='fit':e['fit_case_ids']=['heldout-0'];ids=['heldout-0']
    else:e['norm_corridors']['zone_rates'][0]['max']=.123
    b=candidate(e,can['weights'],ids)
    calls=[]
    def forbidden(*args):calls.append(args);pytest.fail('must reject before native probe')
    with pytest.raises(HandoffError,match='declaration differs'):
        run_staged_trial(c,e,b,p,probe=forbidden,advance_warmup=forbidden,
                         evaluation_dataset_sha256=p['dataset_sha256'],disposable=True)
    assert not calls and owner._version==version and data_sha256(c.export_runtime_state())==before


def test_candidate_and_nested_manifest_metadata_are_typed_exactly():
    c,p,e,b=native_fixture()
    changed=copy.deepcopy(b)
    changed['norm_corridors']['zone_rates'][0]['max']=1 # original float 1.0
    changed['manifest']['norm_corridors']['zone_rates'][0]['max']=1
    with pytest.raises(HandoffError,match='binding mismatch'):validate_candidate(e,changed)
    changed=copy.deepcopy(b)
    changed['manifest']['norm_corridors']['zone_rates'][0]['max']=1
    with pytest.raises(HandoffError,match='contradicts'):validate_candidate(e,changed)


def cortical(mode):
    c=tiny_core()
    col=c.moe_cortex.columns[0]
    n=col.w_fb.w_slow.numel();backing=torch.zeros(n*2)
    if mode=='independent':
        col.w_fb.w_slow.zero_();col.w_rec.w_slow.zero_()
    else:
        col.w_fb.w_slow=backing[:n].reshape_as(col.w_fb.w_slow)
        start=n if mode=='disjoint' else n//2
        col.w_rec.w_slow=backing[start:start+n].reshape_as(col.w_rec.w_slow)
    return c,col,backing


def test_native_overlap_distinct_views_rejected_before_export_or_write():
    c,col,_=cortical('overlap');before=data_sha256(c.export_runtime_state())
    v=col.w_fb.w_slow._version
    with pytest.raises(HandoffError,match='Overlapping'):export_module(c,'cortex/0',make_plan())
    assert col.w_fb.w_slow._version==v and data_sha256(c.export_runtime_state())==before


def test_receiver_overlap_is_rejected_even_with_equal_logical_bytes():
    c,col,backing=cortical('independent')
    e=export_module(c,'cortex/0',make_plan());b=candidate(e,e['base_weights'])
    before=data_sha256(c.export_runtime_state());n=col.w_fb.w_slow.numel()
    col.w_fb.w_slow=backing[:n].reshape_as(col.w_fb.w_slow)
    col.w_rec.w_slow=backing[n//2:n//2+n].reshape_as(col.w_rec.w_slow)
    assert data_sha256(c.export_runtime_state())==before
    v=col.w_fb.w_slow._version
    with pytest.raises(HandoffError,match='Overlapping'):
        with stage_module(c,e,b,disposable=True):pytest.fail('must not enter')
    assert col.w_fb.w_slow._version==v and data_sha256(c.export_runtime_state())==before


@pytest.mark.parametrize('mode',['independent','disjoint'])
def test_native_disjoint_noop_is_byte_and_version_exact(mode):
    c,col,_=cortical(mode);e=export_module(c,'cortex/0',make_plan())
    b=candidate(e,e['base_weights']);before=data_sha256(c.export_runtime_state())
    values=[s.w_slow for s in (col.w_ff,col.w_fb,col.w_rec)]
    versions=[v._version for v in values]
    with stage_module(c,e,b,disposable=True) as receipt:
        assert receipt['runtime_sha256']==before
        assert [v._version for v in values]==versions
    assert [v._version for v in values]==versions
    assert data_sha256(c.export_runtime_state())==before


def test_disjoint_same_storage_transposed_views_allowed_uncertain_overlap_rejected():
    q=torch.zeros(32)
    _require_disjoint_owner_storage({('slot','a'):q[:16].reshape(4,4).T,
                                     ('slot','b'):q[16:].reshape(4,4).T})
    with pytest.raises(HandoffError,match='independent storage|disjoint'):
        _require_disjoint_owner_storage({'a':q[::2],'b':q[1::2]})
    with pytest.raises(HandoffError,match='independent storage|Overlapping'):
        _require_disjoint_owner_storage({'a':q,'b':q})


def test_valid_actual_native_staged_trial_still_exact_and_stage_only():
    c,p,e,b=native_fixture();before=data_sha256(c.export_runtime_state())
    r=run_staged_trial(c,e,b,p,probe=probe,advance_warmup=warmup,
                       evaluation_dataset_sha256=p['dataset_sha256'],disposable=True)
    assert r['status']=='PASS_STAGED_GATES' and r['x_ticks']==0
    assert not r['assimilation_claimed'] and r['original_stage_state_restored']
    assert data_sha256(c.export_runtime_state())==before

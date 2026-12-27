"""Actual native handoff metadata ownership, no-op registration, staged parity."""
import copy
import pytest
import torch
from tools.probes.nightlab_round05_native_response import fixture
from ziwago.organism import native_slot_bundle as nb
from ziwago.organism.trainer_handoff import data_sha256


def owner(seed=19):
    return fixture(seed,capacitance=.1,ff_strength=2.,dwell=3)


def bundle(core):
    x=nb.export_native_bundle(core)
    p=copy.deepcopy(x['weights'])
    # Genuine detached metadata fixture; shared nested object across slots is
    # a caller's construction detail, not permission to alias the artifact.
    shared={'range':[-0.,1.], 'measurements':torch.tensor([-0.,.25])}
    corridors={s:shared for s in x['weights']}
    b=nb.make_native_bundle(x,p,learning_rule_id='fixture',live_refinement_mode='chemistry_gain_only',norm_corridors=corridors)
    return x,p,corridors,b


def test_bundle_original_does_not_mutate_source_export():
    core=owner()
    try:
        initial=data_sha256(core.export_runtime_state())
        x,p,c,b=bundle(core);source=data_sha256(x)
        assert b['original']==x['original']
        b['original']['topology'][0]=99
        assert data_sha256(x)==source
        assert x['original']['topology']==[3,128]
        assert data_sha256(core.export_runtime_state())==initial
    finally:core.close()


def test_binding_slice_distinct_from_export_and_sibling_manifests():
    core=owner()
    try:
        x,p,c,b=bundle(core);source=data_sha256(x)
        one=b['packages']['cortex/0']['manifest']
        another=b['packages']['cortex/1']['manifest']
        assert one['binding_slice']==[128,384]
        one['binding_slice'][0]=0
        assert another['binding_slice']==[128,384]
        assert b['original']['binding_slice']==[128,384]
        assert data_sha256(x)==source
    finally:core.close()


def test_caller_corridor_mutation_cannot_invalidate_already_prepared_bundle():
    core=owner()
    try:
        x,p,c,b=bundle(core);before=data_sha256(b)
        declared=c['cortex/0']
        declared['range'][0]=9.;declared['measurements'][0]=9.
        assert data_sha256(b)==before
        nb._validate(core,x,b)
        assert b['packages']['cortex/0']['manifest']['norm_corridors']['measurements'].view(torch.int32)[0].item()==-2147483648
    finally:core.close()


def test_sibling_and_ablation_corridor_ownership_exact():
    core=owner()
    try:
        x,p,c,b=bundle(core)
        before=data_sha256(b);source=data_sha256(x);origin=data_sha256(c)
        d=nb.make_native_ablation(core,x,b,['cortex/0','cortex/1'])
        d['packages']['cortex/0']['manifest']['norm_corridors']['measurements'][1]=9.
        d['packages']['cortex/0']['manifest']['norm_corridors']['range'][0]=9.
        assert data_sha256(b)==before and data_sha256(x)==source and data_sha256(c)==origin
        assert d['packages']['cortex/1']['manifest']['norm_corridors']['measurements'][1].item()==.25
    finally:core.close()


def test_noop_vocabulary_extension_has_no_write_no_version_change():
    core=owner()
    try:
        loop=core.spiking_language_loop
        # The fixture has 32 SLL IDs; only declare tokenizer-backed known IDs.
        ids=[t for t in loop.token_ids if t in core._id_to_token_raw][:3]
        assert ids
        original=data_sha256(core.export_runtime_state())
        w=loop.w_projector;v=w._version
        r=nb.extend_native_vocabulary(core,ids,authorized=True)
        assert r['old_count']==r['new_count']==len(loop.token_ids) and r['appended_token_ids']==[]
        assert r['preserved_old_columns_sha256']==data_sha256(w)
        assert r['physical_ticks']==0 and data_sha256(core.export_runtime_state())==original
        assert loop.w_projector is w and w._version==v
    finally:core.close()


def test_real_vocabulary_extension_keeps_original_bytes_and_time():
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    core=owner()
    try:
        loop=core.spiking_language_loop=CoincidenceLanguageLoop(core.moe_cortex,seed=20)
        loop.ensure_tokens([0,1,31])
        initial=loop.w_projector.clone()
        tick=core.chemistry.tick
        r=nb.extend_native_vocabulary(core,[0,2,3],authorized=True)
        assert r['appended_token_ids']==[2,3] and r['old_count']==3 and r['new_count']==5
        assert loop.token_ids==[0,1,31,2,3]
        assert data_sha256(initial)==data_sha256(loop.w_projector[:,:3])==r['preserved_old_columns_sha256']
        assert core.chemistry.tick==tick
    finally:core.close()


def test_valid_bundle_staged_actual_rollback_and_rule_mode():
    core=owner()
    try:
        source=nb.export_native_bundle(core);before=data_sha256(core.export_runtime_state())
        p=copy.deepcopy(source['weights'])
        w=p['decoder_sll']['w_projector'];w[:,0].copy_(w[:,1])
        b=nb.make_native_bundle(source,p,learning_rule_id='external-demo',live_refinement_mode='chemistry_gain_only')
        bsha=data_sha256(b);xsha=data_sha256(source)
        with nb.stage_native_bundle(core,source,b,disposable=True) as staged:
            assert staged['status']=='STAGED_ONLY' and not staged['assimilation_claimed']
            assert data_sha256(core.spiking_language_loop.w_projector)==data_sha256(w)
            result=core.teacher_forced_likelihood('What sensory signals?','neurons',native_trace_diagnostics=True)
            assert result['available'] and result['measured_physical_ticks']>0
        assert data_sha256(core.export_runtime_state())==before
        assert data_sha256(b)==bsha and data_sha256(source)==xsha
    finally:core.close()


def test_cross_slot_overlapping_backing_storage_rejected_before_export():
    core=owner()
    try:
        # Distinct PyTorch Tensor owners but physically overlapping weights.
        a,b=[c.w_ff for c in core.moe_cortex.columns[:2]]
        b.w_slow=a.w_slow.view_as(a.w_slow)
        assert a.w_slow is not b.w_slow and a.w_slow.untyped_storage().data_ptr()==b.w_slow.untyped_storage().data_ptr()
        before=data_sha256(core.export_runtime_state())
        versions=(a.w_slow._version,b.w_slow._version)
        with pytest.raises(nb.HandoffError,match='(?i)overlap|storage'):
            nb.export_native_bundle(core)
        assert data_sha256(core.export_runtime_state())==before
        assert (a.w_slow._version,b.w_slow._version)==versions
    finally:core.close()


def test_cross_slot_equal_byte_alias_substitution_rejected_at_verify():
    core=owner()
    try:
        a,b=[c.w_ff for c in core.moe_cortex.columns[:2]]
        b.w_slow.copy_(a.w_slow)
        # Exact source has two independent, equal-byte owner tensors.
        x=nb.export_native_bundle(core)
        cand=nb.make_native_bundle(x,x['weights'],learning_rule_id='fixture',live_refinement_mode='chemistry_gain_only')
        expected=data_sha256(core.export_runtime_state())
        b.w_slow=a.w_slow.view_as(a.w_slow)
        # Typed state SHA alone does not distinguish this cross-owner backing
        # storage substitution; stage admission must enforce independence.
        assert data_sha256(core.export_runtime_state())==expected
        with pytest.raises(nb.HandoffError,match='(?i)overlap|storage'):
            with nb.stage_native_bundle(core,x,cand,disposable=True):
                pytest.fail('aliased receiver must never be staged')
        assert data_sha256(core.export_runtime_state())==expected
    finally:core.close()


def test_cross_slot_disjoint_views_same_backing_storage_remain_legal():
    core=owner()
    try:
        a,b=[c.w_ff for c in core.moe_cortex.columns[:2]]
        orig=[a.w_slow.clone(),b.w_slow.clone()]
        backing=torch.cat([v.flatten() for v in orig])
        a.w_slow=backing[:orig[0].numel()].view_as(orig[0])
        b.w_slow=backing[orig[0].numel():].view_as(orig[1])
        before=data_sha256(core.export_runtime_state())
        x=nb.export_native_bundle(core)
        assert data_sha256(x['weights']['cortex/0']['w_ff'])==data_sha256(orig[0])
        assert data_sha256(x['weights']['cortex/1']['w_ff'])==data_sha256(orig[1])
        assert data_sha256(core.export_runtime_state())==before
    finally:core.close()


@pytest.mark.parametrize('field,value',[('seed',19.),('physical_tick',False),('runtime_version',19.)])
def test_rehashed_source_anchor_numeric_type_alias_rejected(field,value):
    core=owner()
    try:
        x=nb.export_native_bundle(core);before=data_sha256(core.export_runtime_state())
        assert x['original'][field]==value and type(x['original'][field]) is not type(value)
        x['original'][field]=value
        x['export_sha256']=data_sha256({k:v for k,v in x.items() if k!='export_sha256'})
        with pytest.raises(nb.HandoffError,match='(?i)anchor|identity|original|metadata'):
            cand=nb.make_native_bundle(x,x['weights'],learning_rule_id='fixture',live_refinement_mode='chemistry_gain_only')
            with nb.stage_native_bundle(core,x,cand,disposable=True):
                pytest.fail('noncanonical source anchor cannot be staged')
        assert data_sha256(core.export_runtime_state())==before
    finally:core.close()


@pytest.mark.parametrize('field,value',[('seed',True),('tokenizer_sha256','unbound')])
def test_actual_owner_missing_canonical_seed_tokenizer_rejected(field,value):
    core=owner()
    try:
        setattr(core,field,value)
        before=data_sha256(core.export_runtime_state())
        with pytest.raises(nb.HandoffError,match='(?i)seed|tokenizer|identity'):
            nb.export_native_bundle(core)
        assert data_sha256(core.export_runtime_state())==before
    finally:core.close()


def test_v2_rehashed_mixed_rule_manifest_remains_unsupported():
    core=owner()
    try:
        x,p,c,b=bundle(core);before=data_sha256(core.export_runtime_state())
        b['packages']['cortex/1']['manifest']['learning_rule_id']='different-rule'
        b['bundle_sha256']=data_sha256({k:v for k,v in b.items() if k!='bundle_sha256'})
        with pytest.raises(nb.HandoffError,match='inconsistent'):
            with nb.stage_native_bundle(core,x,b,disposable=True):
                pytest.fail('mixed rules require a new versioned contract')
        assert data_sha256(core.export_runtime_state())==before
    finally:core.close()

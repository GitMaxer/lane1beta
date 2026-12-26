"""Wave33 diagnostic integrity; no new native decoding or learning semantics."""
import copy
import math
from dataclasses import replace
import pytest
import torch

from ziwago.cognition.language.eos_objective import (
    CONTINUE, eos_metrics, native_eos_row,
)
from ziwago.cognition.language.representation_ceiling import (
    paired_margin_ceiling, diagnose_native_replay_pairs,
)
from ziwago.cognition.language.trace_role_geometry import (
    RoleTraceBatch, apply_native_role_gate,
)
from ziwago.cortex.trace_frozen_replay import FrozenReplayBatch, _payload, _prepare
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.native_replay_capture import NativeReplayCase,capture_native_replay_cases
from test_trace_first_trainer import tiny


@pytest.mark.parametrize('dtype,big',[(torch.float32,1e20),(torch.float64,1e200)])
def test_eos_probability_and_loss_invariant_to_common_logit_offset(dtype,big):
    raw=torch.full((3,),big,dtype=dtype)
    out=native_eos_row([0,1,2],raw,0,eventful=True)
    assert out['eos_probability']==pytest.approx(1/3,rel=1e-6)
    assert out['eos_rank']==1 and out['winner_token_id']==0
    x=torch.ones(1,1,dtype=dtype);w=raw[None,:]
    y=torch.tensor([1]);cl=torch.tensor([CONTINUE]);event=torch.tensor([True])
    for chunk in (1,2,3):
        m=eos_metrics(x,w,y,cl,event,eos_column=0,chunk=chunk)['continue']
        assert m['mean_eos_p']==pytest.approx(1/3,rel=1e-6)
        assert m['mean_target_nll']==pytest.approx(math.log(3),rel=1e-6)
        assert m['eos_top1']==1 and m['target_correct']==0


def test_fp64_eos_metrics_do_not_invent_argmax_ties():
    x=torch.ones(1,1,dtype=torch.float64)
    w=torch.tensor([[1.,1.+1e-12]],dtype=torch.float64)
    y=torch.tensor([1]);cl=torch.tensor([CONTINUE]);event=torch.tensor([True])
    m=eos_metrics(x,w,y,cl,event,eos_column=0,chunk=1)['continue']
    assert m['eos_top1']==0 and m['target_correct']==1
    assert m['mean_eos_rank']==2
    assert m['mean_eos_margin']==pytest.approx(-1e-12,rel=2e-4)
    native=native_eos_row([0,1],(x@w)[0],0,eventful=True)
    assert native['winner_token_id']==1 and native['eos_rank']==2


def test_finite_input_unrepresentable_eos_margin_fails_closed():
    huge=torch.finfo(torch.float64).max
    raw=torch.tensor([huge,-huge],dtype=torch.float64)
    with pytest.raises(ValueError,match='unrepresentable'):
        native_eos_row([0,1],raw,0,eventful=True)
    x=torch.ones(1,1,dtype=torch.float64);w=raw[None,:]
    y=torch.tensor([1]);cl=torch.tensor([CONTINUE]);event=torch.tensor([True])
    with pytest.raises(ValueError,match='unrepresentable'):
        eos_metrics(x,w,y,cl,event,eos_column=0,chunk=1)


def test_paired_margin_tiny_finite_difference_is_not_collision():
    a=torch.tensor([[1e-200,0.]],dtype=torch.float64)
    b=torch.zeros_like(a);w=torch.eye(2,dtype=torch.float64)
    y=torch.tensor([0]);z=torch.tensor([1])
    out=paired_margin_ceiling(a,b,w,y,z,required_margin=1e-210)
    row=out['rows'][0]
    assert out['exact_feature_collisions']==0
    assert row['distance']==pytest.approx(1e-200,rel=1e-15,abs=0)
    assert row['necessary_condition_met'] and row['margin_upper_bound']>0
    # Finite operands can still yield a geometrically unrepresentable result.
    huge=torch.finfo(torch.float64).max
    with pytest.raises(ValueError,match='Unrepresentable'):
        paired_margin_ceiling(torch.tensor([[huge,0.]],dtype=torch.float64),
                              torch.tensor([[-huge,0.]],dtype=torch.float64),w,y,z)


def _cases(core):
    a=NativeReplayCase('a','scene','Which neuron','neurons',('neurons',))
    b=NativeReplayCase('b','scene','Which signal','sensory',('sensory',))
    assert core.encode_text(a.response)!=core.encode_text(b.response)
    return a,b


def test_pair_geometry_respects_actual_captured_feature_within_parity_tolerance(tiny,tmp_path):
    # Explicitly constructed numerical fixture, not a purported native
    # trace. The digest is content identity, not proof it was observed.
    # Run actual source's parity validator and full paired geometry entry point
    # with a genuine small-organism anchor.
    cases=_cases(tiny)
    path=tmp_path/'anchor.pt';anchor=save_trace_anchor(tiny,path)
    x=torch.ones(2,516)
    event=torch.ones(2,dtype=torch.bool)
    role=RoleTraceBatch(torch.ones(2,4,256),event)
    recon=apply_native_role_gate(x,role)
    observed=recon.clone()
    observed[1,0]+=1e-6
    assert torch.allclose(observed,recon,rtol=2e-6,atol=2e-7)
    assert not torch.equal(observed[0],observed[1])
    targets=torch.tensor([tiny.encode_text(c.response)[0] for c in cases])
    tick=torch.tensor([[1],[1]])
    batch=FrozenReplayBatch(('a:0','b:0'),('scene','scene'),x,role,observed,
        tick,torch.ones_like(tick,dtype=torch.bool),torch.ones_like(tick,dtype=torch.bool),targets)
    reconstructed,_,_,_,_=_prepare(batch,tiny.spiking_language_loop,'cpu')
    assert torch.equal(reconstructed[0],reconstructed[1])
    receipt={'status':'CAPTURED_NOT_ACCEPTED','anchor':anchor['anchor'],
             'batch_sha256':data_sha256(_payload(batch)),
             'cases_sha256':data_sha256([vars(c) for c in cases])}
    before=export_native_bundle(tiny)['export_sha256']
    r=diagnose_native_replay_pairs(tiny,batch,cases,receipt,[('a:0','b:0')],
                                  anchor_path=path,anchor_receipt=anchor)
    assert r['geometry_feature_source']=='captured_post_role_native_decoder_input'
    assert r['geometry']['exact_feature_collisions']==0
    assert r['geometry']['rows'][0]['distance']>0
    assert r['max_abs_reconstructed_input_difference']>0
    assert r['source_restored'] and r['actual_native_ticks']==0
    assert export_native_bundle(tiny)['export_sha256']==before
    # Symmetric case: parity reconstruction can differ while actual read is
    # identical; the observed vector, not approximation, controls diagnosis.
    pre=x.clone();pre[1,0]+=1e-6
    batch=replace(batch,pre_role=pre,captured_post_role=recon)
    receipt=dict(receipt,batch_sha256=data_sha256(_payload(batch)))
    r=diagnose_native_replay_pairs(tiny,batch,cases,receipt,[('a:0','b:0')],
                                  anchor_path=path,anchor_receipt=anchor)
    assert r['geometry']['exact_feature_collisions']==1
    assert r['geometry']['rows'][0]['distance']==0
    assert export_native_bundle(tiny)['export_sha256']==before


def test_genuine_small_native_pair_capture_restores_and_reports_actual_geometry(tiny,tmp_path):
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    cases=_cases(tiny)
    path=tmp_path/'real-anchor.pt';anchor=save_trace_anchor(tiny,path)
    before=export_native_bundle(tiny)['export_sha256']
    batch,receipt=capture_native_replay_cases(tiny,cases,anchor_path=path,anchor_receipt=anchor,
        disposable=True,max_positions=8,max_seconds=60.)
    r=diagnose_native_replay_pairs(tiny,batch,cases,receipt,[('a:0','b:0')],
                                 anchor_path=path,anchor_receipt=anchor)
    assert r['source_restored'] and r['actual_native_ticks']==0
    ids=[batch.case_ids.index('a:0'),batch.case_ids.index('b:0')]
    if bool(batch.role.eventful[ids].all()):
        loop=tiny.spiking_language_loop
        x=loop.decoder_input(batch.captured_post_role[ids]).to(loop.w_projector)
        expected=(x[0].double()-x[1].double()).norm().item()
        assert r['geometry']['rows'][0]['distance']==pytest.approx(expected,abs=1e-12)
    else:
        assert r['geometry'] is None and r['eventless_pairs']==[['a:0','b:0']]
    assert export_native_bundle(tiny)['export_sha256']==before


def test_family_margin_certificate_disproves_all_pairwise_easy_cases():
    from tools.probes.role_family_margin_hull import role_family_margin_hull
    # Each cross-label pair has distance sqrt(2), sufficient pairwise distance
    # but no common decoder direction can satisfy both signs of either axis.
    x=torch.tensor([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    for i in (0,1):
        for j in (2,3):
            assert (x[i]-x[j]).norm()>1.
    r=role_family_margin_hull(x.numpy(),[1,1,-1,-1],required_margin=.1,
                               unambiguous_targets_declared=True)
    assert r['status']=='PAIR_BALL_INFEASIBLE_AT_REQUIRED_MARGIN'
    assert r['relaxed_upper_bound']<1e-10
    assert not r['full_vocabulary_verified'] and not r['release_permitted']


def test_family_margin_certificate_matches_analytic_separable_case():
    import numpy as np
    from tools.probes.role_family_margin_hull import role_family_margin_hull
    x=np.array([[1.,0.],[1.,1.],[-1.,0.],[-1.,-1.]])
    y=np.array([1,1,-1,-1])
    r=role_family_margin_hull(x,y,required_margin=1.5,unambiguous_targets_declared=True)
    assert r['status']=='PAIR_BALL_MARGIN_WITNESS'
    assert r['relaxed_lower_bound']==pytest.approx(2,abs=1e-10)
    assert r['relaxed_upper_bound']==pytest.approx(2,abs=1e-10)
    assert np.min(y*(x@r['relaxed_column_difference']))==pytest.approx(2)
    assert np.linalg.norm(r['relaxed_column_difference'])==pytest.approx(2)
    with pytest.raises(ValueError,match='unambiguous'):
        role_family_margin_hull(x,y)


def test_pair_rejects_receipt_whose_canonical_answer_is_not_accepted(tiny,tmp_path):
    cases=_cases(tiny)
    path=tmp_path/'bad-annotation-anchor.pt';anchor=save_trace_anchor(tiny,path)
    # Construct one accepted continuation that happens to begin with the
    # canonical token but does not include the canonical complete answer.
    wrong=replace(cases[0],acceptable_responses=(cases[0].response+' other',))
    mismatched=(wrong,cases[1])
    pre=torch.ones(2,516)
    role=RoleTraceBatch(torch.ones(2,4,256),torch.ones(2,dtype=torch.bool))
    tick=torch.tensor([[1],[1]])
    batch=FrozenReplayBatch(('a:0','b:0'),('scene','scene'),pre,role,
        apply_native_role_gate(pre,role),tick,torch.ones_like(tick,dtype=torch.bool),
        torch.ones_like(tick,dtype=torch.bool),torch.tensor([tiny.encode_text(c.response)[0] for c in cases]))
    receipt={'status':'CAPTURED_NOT_ACCEPTED','anchor':anchor['anchor'],
             'batch_sha256':data_sha256(_payload(batch)),
             'cases_sha256':data_sha256([vars(c) for c in mismatched])}
    before=export_native_bundle(tiny)['export_sha256']
    with pytest.raises(ValueError,match='must belong'):
        diagnose_native_replay_pairs(tiny,batch,mismatched,receipt,[('a:0','b:0')],
                                     anchor_path=path,anchor_receipt=anchor)
    assert export_native_bundle(tiny)['export_sha256']==before


def test_override_signature_does_not_poison_class_evaluation_cache():
    from unittest.mock import patch
    from test_v19_spiking_language import tiny_core
    from ziwago.organism import flat as fm
    first=tiny_core()
    first._neuromod_reference=dict(first._raw_neuromod_gains())
    cls=type(first.life)
    old=fm._EVALUATION_PATCH_PLAN_CACHE.pop(cls,None)
    try:
        # The first inspection sees a transient Mock, not the class method.
        # It must never publish **kwargs as a class-wide learning contract.
        before=data_sha256(first.export_runtime_state())
        with patch.object(first.life,'_update_limbic',
                          side_effect=RuntimeError('late injected failure')):
            base=fm._evaluation_patch_plan(first.life)
            assert '_update_limbic' not in {r[0] for r in base}
            assert '_update_limbic' not in {r[0] for r in fm._evaluation_instance_patch_plan(first.life)}
            with pytest.raises(RuntimeError,match='late injected failure'):
                with first.evaluation_context():
                    first.life.tick(first,torch.ones(64)*.2)
        assert data_sha256(first.export_runtime_state())==before

        second=tiny_core()
        second._neuromod_reference=dict(second._raw_neuromod_gains())
        assert fm._evaluation_patch_plan(second.life) is base
        source=data_sha256(second.export_runtime_state())
        # Same process, cache populated during first mock. Unpatched actual
        # _update_limbic must receive no invented keyword.
        with second.evaluation_context():
            second.life.tick(second,torch.ones(64)*.2)
        assert data_sha256(second.export_runtime_state())==source

        original=second.life._update_limbic
        observed=[]
        def legitimate_override(bundle,relay,plastic,modulate_chemistry=True,*,learn=True):
            observed.append(learn)
            return original(bundle,relay,plastic and learn,modulate_chemistry=modulate_chemistry)
        with patch.object(second.life,'_update_limbic',new=legitimate_override):
            assert '_update_limbic' in {r[0] for r in fm._evaluation_instance_patch_plan(second.life)}
            with second.evaluation_context():
                second.life.tick(second,torch.ones(64)*.2)
        assert observed==[False]
        assert fm._evaluation_patch_plan(second.life) is base
        assert data_sha256(second.export_runtime_state())==source
        with second.evaluation_context():
            second.life.tick(second,torch.ones(64)*.2)
        assert data_sha256(second.export_runtime_state())==source
    finally:
        fm._EVALUATION_PATCH_PLAN_CACHE.pop(cls,None)
        if old is not None:fm._EVALUATION_PATCH_PLAN_CACHE[cls]=old

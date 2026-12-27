"""Actual native forward/rollout and compact, reversible projector statistics."""
from dataclasses import replace
from types import SimpleNamespace
import hashlib
import pytest
import torch

from ziwago.research.native_continual import (
    SequenceCase,TrainingCapture,capture_training_sequence,feature_coordinates,
    assert_disjoint_sequence_families,compute_projector_proposal,score_closed_loop,
    retention_compare,continual_component_gate,
)
from ziwago.research.compact_projector import advance_compact_projector
from ziwago.organism.trainer_handoff import data_sha256


def _sha(s):return hashlib.sha256(s.encode()).hexdigest()


def _loop():
    return SimpleNamespace(architecture_id='linear-test-coordinate',d_features=4,
                           token_ids=list(range(32)),w_projector=torch.zeros(4,32))


def _capture(loop,name,values,labels,split='old_train'):
    x=torch.tensor(values,dtype=torch.float32)
    return TrainingCapture(name,f'family-{name}',split,_sha(name),tuple(loop.token_ids),
                           feature_coordinates(loop),x,torch.tensor(labels,dtype=torch.long),len(x),len(x),0)


def test_compact_state_exact_native_cumulative_and_retract_replace():
    loop=_loop()
    a=_capture(loop,'a',[[1.,0,0,0],[0,1.,0,0]],[1,2])
    b=_capture(loop,'b',[[0,0,1.,0],[0,0,0,1.]],[3,4],split='new_train')
    c=_capture(loop,'c',[[1.,1.,0,0]],[5],split='continued_train')
    original=loop.w_projector.clone()
    one=advance_compact_projector(loop,[a])
    assert one['active_columns']==2 and one['full_columns']==32
    assert one['persistent_tensor_bytes']<one['dense_tensor_bytes']
    two=advance_compact_projector(loop,[b],prior=one['state'],expected_prior_sha256=one['state_sha256'])
    oracle=compute_projector_proposal(loop,[a,b])
    assert torch.equal(two['candidate'],oracle['candidate'])
    assert 'features' not in two['state'] and 'targets' not in two['state']
    before=data_sha256(two['state'])
    revised=advance_compact_projector(loop,[c],prior=two['state'],expected_prior_sha256=two['state_sha256'],retract=[a])
    clean=compute_projector_proposal(loop,[b,c])
    assert torch.equal(revised['candidate'],clean['candidate'])
    assert revised['active_receipt_count']==2 and revised['receipt_count']==3
    assert revised['state']['active_columns'].tolist()==[3,4,5]
    assert data_sha256(two['state'])==before and torch.equal(loop.w_projector,original)
    with pytest.raises(ValueError,match='already retracted'):
        advance_compact_projector(loop,[],prior=revised['state'],expected_prior_sha256=revised['state_sha256'],retract=[a])
    with pytest.raises(ValueError,match='already consumed'):
        advance_compact_projector(loop,[a],prior=revised['state'],expected_prior_sha256=revised['state_sha256'])


def test_compact_digest_coordinate_budget_and_receipt_fail_closed():
    loop=_loop();a=_capture(loop,'a',[[1.,0,0,0]],[1]);b=_capture(loop,'b',[[0,1.,0,0]],[2])
    first=advance_compact_projector(loop,[a],max_receipts=2)
    before=data_sha256(first['state'])
    with pytest.raises(ValueError):advance_compact_projector(loop,[b],prior=first['state'],expected_prior_sha256='0'*64,max_receipts=2)
    with pytest.raises(ValueError,match='already consumed'):
        advance_compact_projector(loop,[a],prior=first['state'],expected_prior_sha256=before,max_receipts=2)
    altered=replace(a,features=a.features*2)
    with pytest.raises(ValueError,match='altered'):
        advance_compact_projector(loop,[b],prior=first['state'],expected_prior_sha256=before,max_receipts=2,retract=[altered])
    with pytest.raises(ValueError,match='coordinate'):
        advance_compact_projector(loop,[replace(b,coordinates_sha256='a'*64)])
    second=advance_compact_projector(loop,[b],prior=first['state'],expected_prior_sha256=before,max_receipts=2)
    c=_capture(loop,'c',[[0,0,1.,0]],[3])
    with pytest.raises(ValueError,match='budget'):
        advance_compact_projector(loop,[c],prior=second['state'],expected_prior_sha256=second['state_sha256'],max_receipts=2)
    assert data_sha256(first['state'])==before
    tampered={**first['state'],'counts_support':torch.tensor([-1])}
    with pytest.raises(ValueError,match='statistics'):
        advance_compact_projector(loop,[b],prior=tampered,expected_prior_sha256=data_sha256(tampered),max_receipts=2)


def test_disjoint_prompt_family_and_training_split():
    a=SequenceCase('a','fa','cuea','old_train',(17,31))
    b=SequenceCase('b','fb','cueb','old_holdout',(18,31))
    assert_disjoint_sequence_families([a],[b])
    with pytest.raises(ValueError):assert_disjoint_sequence_families([a],[replace(b,family_id='fa')])
    with pytest.raises(ValueError):assert_disjoint_sequence_families([a],[replace(b,prompt='cuea')])
    with pytest.raises(ValueError):assert_disjoint_sequence_families([a,a])
    with pytest.raises(ValueError):SequenceCase('x','f','q','unknown',(1,31))


def test_real_516d_training_prefill_and_production_free_rollout_no_leakage():
    from tools.probes.deep_research_v_native_continual import make_core,cases_for
    core=make_core(42);cases=cases_for(42,train_families=1,holdout_families=1)
    before=data_sha256(core.export_runtime_state())
    train=tuple(capture_training_sequence(core,c) for c in cases['old']['train'])
    assert all(c.features.shape==(3,516) and c.eventless_positions==0 for c in train)
    assert data_sha256(core.export_runtime_state())==before
    assert '_language_token_distribution' not in vars(core)
    with pytest.raises(ValueError,match='split'):
        capture_training_sequence(core,cases['old']['holdout'][0])
    proposal=advance_compact_projector(core.spiking_language_loop,train)
    assert data_sha256(core.export_runtime_state())==before
    core.spiking_language_loop.w_projector.copy_(proposal['candidate'])
    before_free=data_sha256(core.export_runtime_state())
    result=score_closed_loop(core,cases['old']['holdout'],max_tokens=4)
    assert result['cases']==2 and not result['release_permitted']
    assert all(row['physical_ticks']>0 and len(row['decision_ids'])<=4 for row in result['rows'])
    assert data_sha256(core.export_runtime_state())==before_free
    assert '_language_token_distribution' not in vars(core)
    with pytest.raises(ValueError,match='split'):
        score_closed_loop(core,cases['old']['train'])


def _report(correct):
    return {'rows':[{'case_id':'a','family_id':'f','split':'old_holdout','expected_ids':(17,31),
                     'completed_exact':correct}],
            'cases':1,'exact':int(correct),'eventless':0,'learned_eos':1,'position_correct':int(correct)*2}


def test_paired_retention_no_false_zero_baseline_or_unverified_promotion():
    no=retention_compare(_report(False),_report(False))
    assert no['status']=='no_baseline_competence' and no['retained_fraction'] is None
    veto=continual_component_gate([no],_report(True))
    assert not veto['component_candidate_pass'] and not veto['release_permitted']
    lost=retention_compare(_report(True),_report(False))
    assert lost['lost_correct']==1
    assert not continual_component_gate([lost],_report(True))['component_candidate_pass']
    kept=retention_compare(_report(True),_report(True))
    assert kept['retained_fraction']==1.
    gate=continual_component_gate([kept],_report(True))
    assert gate['component_candidate_pass'] and not gate['release_permitted']
    different=_report(True);different['rows'][0]['expected_ids']=(18,31)
    with pytest.raises(ValueError):retention_compare(_report(True),different)


def test_frozen_policy_can_be_checked_through_real_free_runner_without_label_injection():
    from tools.probes.deep_research_v_native_continual import make_core,cases_for
    from ziwago.research.shared_calibration import CalibrationPolicy
    from ziwago.research.shared_probe import projector_binding
    core=make_core(42);cases=cases_for(42,train_families=1,holdout_families=1)['old']['holdout']
    policy=CalibrationPolicy(1.,('calibration-family',),projector_binding(core.spiking_language_loop),
                             ('calibration-case',),(_sha('calibration-snapshot'),),'fit_only_candidate')
    before=data_sha256(core.export_runtime_state())
    baseline=score_closed_loop(core,cases,max_tokens=2)
    controlled=score_closed_loop(core,cases,max_tokens=2,research_policy=policy)
    assert baseline['rows']==controlled['rows']
    assert len(controlled['research_policy_receipts'])>0
    assert all(r['tdr_gain']==1. and not r['applied'] and not r['decoder_logit_path']
               for r in controlled['research_policy_receipts'])
    assert data_sha256(core.export_runtime_state())==before
    assert '_language_token_distribution' not in vars(core)
    with pytest.raises(ValueError,match='family'):
        score_closed_loop(core,cases,research_policy=replace(policy,fit_families=(cases[0].family_id,)))
    with pytest.raises(ValueError,match='binding'):
        score_closed_loop(core,cases,research_policy=replace(policy,projector_sha256='0'*64))


def test_compact_folded_solver_keeps_all_unseen_native_vocabulary_columns():
    from ziwago.research.compact_projector import solve_compact_support,expand_compact_solution
    loop=_loop()
    a=_capture(loop,'a',[[1.,0,0,0],[0,1.,0,0]],[1,2])
    b=_capture(loop,'b',[[0,0,1.,0],[0,0,0,1.]],[3,4],split='new_train')
    record=advance_compact_projector(loop,[a,b])
    before=loop.w_projector.clone()
    folded=solve_compact_support(loop,record['state'],expected_sha256=record['state_sha256'],block_size=2)
    assert not folded['full_rhs_allocated'] and folded['full_vocabulary_count']==32
    assert folded['supported_weights'].shape==(4,4)
    expanded=expand_compact_solution(loop,folded)
    torch.testing.assert_close(expanded,record['candidate'],rtol=1e-6,atol=1e-7)
    assert torch.equal(loop.w_projector,before)
    with pytest.raises(ValueError):solve_compact_support(loop,record['state'],expected_sha256='0'*64)

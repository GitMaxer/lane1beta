"""Partial ancestry, causal pre-Mesh dose, and held-out calibration."""
from dataclasses import asdict,replace
import hashlib
import math
import pytest
import torch

from ziwago.research.shared_cues import SharedCueControl,shared_rank_mass,resolve_shared_control,shared_control_grid
from ziwago.research.shared_calibration import (
    ARM_NAMES,ArmOutcome,SharedCase,fit_policy,evaluate_policy,load_shared_cases,
)


def test_partial_rank_support_bounds_tied_owner_and_unknown():
    owners={1:[4],2:[4,5],3:[7]}
    support={1:.5,2:.8,3:.2}
    ranks={1:1.,2:1.,3:1.}
    ep={'context_nonzero':True,'used_token_ids':[1]}
    tdr={'context_nonzero':True,'used_token_ids':[1,2,3],'used_token_weights':{1:.2,2:.3,3:.5}}
    result=shared_rank_mass(owners,support,ranks,ep,tdr)
    assert result['status']=='measured_partial_support'
    assert result['lower']==pytest.approx(.1) and result['upper']==pytest.approx(.34)
    assert shared_rank_mass({1:[4]},support,ranks,ep,tdr)['status']=='unobserved'
    assert shared_rank_mass(owners,{1:2.},ranks,ep,tdr)['status']=='unobserved'
    assert shared_rank_mass(owners,support,ranks,{},tdr)['status']=='no_joint_cue'
    r=resolve_shared_control(SharedCueControl('overlap',overlap_lambda=1),{'shared_rank_mass':result})
    assert r['tdr_gain']==pytest.approx(.9) and r['episodic_gain']==1 and r['applied']
    assert resolve_shared_control(SharedCueControl('overlap',overlap_lambda=1),{})['tdr_gain']==1
    assert not r['release_permitted']


@pytest.mark.parametrize('bad',[dict(mode='overlap',overlap_lambda=.7),dict(mode='factorial',tdr_gain=.5),
                                dict(mode='overlap',episodic_gain=0),dict(mode='overlap',overlap_lambda=True),
                                dict(mode='factorial',overlap_lambda=.5),dict(mode='wrong')])
def test_control_rejects_non_registered_values(bad):
    with pytest.raises(ValueError): SharedCueControl(**bad)


def _sha(s):return hashlib.sha256(s.encode()).hexdigest()


def case(name,split,losses=(1.,.8,.7,1.,1.,1.),ranks=(1,1,1,1,1,1),*,family=None,model='model'):
    return SharedCase(name,family or name,split,_sha(name),_sha(model),.4,
                      tuple(ArmOutcome(arm,'scored',loss,rank) for arm,loss,rank in zip(ARM_NAMES,losses,ranks)))


def test_calibration_selects_only_fit_family_and_vetoes_rank_regression():
    fit=[case(f'f{i}','calibration') for i in range(3)]
    p,stats=fit_policy(fit)
    assert p.overlap_lambda==1. and p.control_for(_sha('model')).overlap_lambda==1.
    held=[case(f'h{i}','heldout',losses=(1.,.8,.6,1.,1.,1.),ranks=(1,1,2,1,1,1)) for i in range(2)]
    result=evaluate_policy(p,held)
    assert result['selected_heldout_delta']['mean_paired_nll_delta']<0
    assert 'heldout_rank_regression' in result['component_veto_reasons']
    assert not result['component_candidate_pass'] and not result['release_permitted']
    with pytest.raises(ValueError): fit_policy(fit+held)
    with pytest.raises(ValueError): p.control_for(_sha('other'))
    with pytest.raises(ValueError,match='family'):
        evaluate_policy(p,[replace(held[0],family_id=fit[0].family_id),held[1]])
    with pytest.raises(ValueError,match='receipt'):
        evaluate_policy(p,[replace(held[0],snapshot_sha256=fit[0].snapshot_sha256),held[1]])
    with pytest.raises(ValueError,match='projector'):
        evaluate_policy(p,[replace(h,projector_sha256=_sha('wrong')) for h in held])
    revised=[case(f'h{i}','heldout',losses=(.1,.2,3.,1.,1.,1.)) for i in range(2)]
    assert evaluate_policy(p,revised)['selected_lambda']==1.


def test_censored_rows_and_baseline_prevent_nonzero_candidate():
    fit=[case(f'f{i}','calibration') for i in range(3)]
    row=fit[0]
    fit[0]=replace(row,outcomes=(row.outcomes[0],ArmOutcome('lambda05','eventless',None,None),*row.outcomes[2:]))
    policy,report=fit_policy(fit)
    assert policy.overlap_lambda==0. and report['complete_lambda_cases']==2
    assert report['censored_by_arm']['lambda05']['eventless']==1
    assert report['cases']==3
    with pytest.raises(ValueError):ArmOutcome('lambda0','eventless',1.,1)
    with pytest.raises(ValueError):fit_policy([fit[0],replace(fit[1],snapshot_sha256=fit[0].snapshot_sha256)])
    baseline,_=fit_policy([case(f'f{i}','calibration',losses=(.1,.2,.3,1.,1.,1.)) for i in range(3)])
    assert baseline.status=='baseline_selected' and baseline.overlap_lambda==0.


def test_family_balanced_not_row_balanced_and_factorial_sign():
    fit=[case('a','calibration',losses=(1.,.9,.8,2.,3.,5.),family='A'),
         case('b','calibration',losses=(1.,.9,.8,2.,3.,5.),family='B')]
    fit.extend(case(f'c{i}','calibration',losses=(1.,1.2,1.3,2.,3.,5.),family='C') for i in range(6))
    policy,report=fit_policy(fit)
    assert report['grid']['lambda1']['mean_paired_nll_delta']==pytest.approx(-.1/3)
    assert policy.overlap_lambda==1.
    assert report['factorial_family_mean_nll_interaction']==1.


def test_serialized_report_exact_split_contract():
    from tools.probes.evaluate_shared_cue_calibration import evaluate
    c=[case(f'f{i}','calibration') for i in range(3)]
    h=[case(f'h{i}','heldout') for i in range(2)]
    import json
    report=json.loads(json.dumps({'shared_cue_schema':'ziwago.research.shared_cue_cases.v1',
            'intervention_scope':'single_target_step_given_shared_prefix',
            'shared_cue_cases':[asdict(a) for a in c+h],
            'family_split':{'unit':'semantic_prompt_family','fit_groups':[a.family_id for a in c],
                             'evaluation_groups':[a.family_id for a in h]}}))
    assert evaluate(report)['heldout_evaluation']['component_candidate_pass']
    assert not evaluate(report)['release_permitted']
    report['shared_cue_cases'][-1]['family_id']='f0'
    with pytest.raises(ValueError):load_shared_cases(report)


def test_native_post_normalization_shared_gain_same_snapshot_and_real_events():
    from test_v19_spiking_language import tiny_core
    from test_research_native_version_routes import fixture
    d,q,rec,route=fixture();core=tiny_core()
    core.ba44_syntax_enabled=False;core.life.hippo=d;core.life._last_hippo=rec
    core._neuromod_reference=dict(core._raw_neuromod_gains())
    for i in (17,18):core.dendritic_plateau_readout._ensure_token_col(i)
    core.spiking_language_loop.ensure_tokens([17,18])
    before=core.spiking_language_loop.w_projector.clone()
    with pytest.raises(ValueError,match='read-only'):
        core._language_token_distribution(q,[],0,research_shared_control=SharedCueControl('overlap'))
    rows={}
    with core.evaluation_context():
        snap=core.export_runtime_state(reuse_tensors=True)
        for name,control in ((None,None),*shared_control_grid()):
            core.load_runtime_state(snap,remove_missing_attributes=True)
            ids,logits,out,l5=core._language_token_distribution(q,[],0,research_version_route=route,
                **({'research_shared_control':control} if control is not None else {'research_trace_ancestry':True}))
            context=core._last_mesh_context
            rows[name]=(ids,logits.clone(),out.spike_count_window.clone(),l5.clone(),dict(context))
        assert rows[None][0]==rows['lambda0'][0]==[17,18]
        assert all(torch.equal(a,b) for a,b in zip(rows[None][1:4],rows['lambda0'][1:4]))
        zero=rows['lambda0'][-1];full=rows['lambda1'][-1]
        assert zero['research_source_ancestry']['shared_rank_mass']['lower']>0
        assert zero['research_source_ancestry']['effective_pre_mesh_sha256']==rows[None][-1]['research_source_ancestry']['effective_pre_mesh_sha256']
        assert full['research_shared_control']['tdr_gain']<1.
        assert full['research_source_ancestry']['effective_pre_mesh_sha256']!=zero['research_source_ancestry']['effective_pre_mesh_sha256']
        assert rows['e0t0'][-1]['research_effective_input_sources']==zero['input_sources']-2
        assert rows['e0t1'][-1]['tdr_context_candidates']==zero['tdr_context_candidates']
        assert float(rows['lambda0'][2].sum())>0
        with pytest.raises(ValueError,match='exclusive'):
            core._language_token_distribution(q,[],0,research_shared_control=SharedCueControl('overlap'),research_cue_control=('tdr','sham'))
    assert torch.equal(before,core.spiking_language_loop.w_projector)


def test_stepwise_native_shared_arm_receipt_has_worst_rank_and_events(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'tools'/'probes'))
    from tools.probes.mesh_source_reliability_stepwise import _score_branch
    from test_research_native_version_routes import fixture
    from test_v19_spiking_language import tiny_core
    d,q,rec,route=fixture();core=tiny_core()
    core.ba44_syntax_enabled=False;core.life.hippo=d;core.life._last_hippo=rec
    core._neuromod_reference=dict(core._raw_neuromod_gains())
    for i in (17,18):core.dendritic_plateau_readout._ensure_token_col(i)
    core.spiking_language_loop.ensure_tokens([17,18])
    with core.evaluation_context():
        snap=core.export_runtime_state(reuse_tensors=True)
        row=_score_branch(core,{'response_ids':[18]},q,0,snap,'fixture',use_tdr=True,ablation={},
                          research_shared_control=SharedCueControl('factorial'))
        assert row['mesh_eventful'] and row['score_finite'] and row['target_worst_rank']>=row['target_rank']
        assert row['snapshot_restored'] and 'research_shared_control' in row['mesh_context']


def test_fixture_train_calibration_heldout_separation_no_release():
    from tools.probes.deep_research_v_shared_cues import run
    report=run(seeds=(42,),train_families=2,fit_families=3,heldout_families=2)
    result=report['results'][0]
    assert result['training_event_cases']==4
    assert result['fit']['cases']==6 and result['evaluation']['heldout']['cases']==4
    assert not report['release_permitted'] and not result['evaluation']['release_permitted']


def test_receiver_capture_helper_restores_common_state_and_reports_six_arms():
    from test_v19_spiking_language import tiny_core
    from test_research_native_version_routes import fixture
    from ziwago.research.shared_probe import capture_native_shared_case,projector_binding
    d,q,rec,route=fixture();core=tiny_core()
    core.ba44_syntax_enabled=False;core.life.hippo=d;core.life._last_hippo=rec
    core._neuromod_reference=dict(core._raw_neuromod_gains())
    for i in (17,18):core.dendritic_plateau_readout._ensure_token_col(i)
    core.spiking_language_loop.ensure_tokens([17,18])
    kwargs=dict(case_id='c',family_id='f',split='calibration',research_version_route=route)
    with pytest.raises(ValueError,match='evaluation'):
        capture_native_shared_case(core,q,[],0,18,**kwargs)
    with core.evaluation_context():
        rng=torch.get_rng_state().clone()
        binding=projector_binding(core.spiking_language_loop)
        tick=core.moe_cortex.global_clock_tick
        c,rows=capture_native_shared_case(core,q,[],0,18,**kwargs)
        assert tuple(rows)==ARM_NAMES and c.projector_sha256==binding
        assert c.overlap_lower>0 and all(r['native_eventful'] for r in rows.values())
        assert torch.equal(torch.get_rng_state(),rng)
        assert core.moe_cortex.global_clock_tick==tick
        assert projector_binding(core.spiking_language_loop)==binding


def test_rank_guarded_fit_rejects_loss_gain_that_hurts_training_rank():
    fit=[case(f'f{i}','calibration',losses=(1.,.8,.7,1.,1.,1.),ranks=(1,1,2,1,1,1)) for i in range(3)]
    p,_=fit_policy(fit,selection_rule='rank_guarded')
    assert p.overlap_lambda==.5 and p.selection_rule=='rank_guarded'
    baseline,_=fit_policy([replace(c,outcomes=(c.outcomes[0],replace(c.outcomes[1],rank=2),*c.outcomes[2:])) for c in fit],
                          selection_rule='rank_guarded')
    assert baseline.overlap_lambda==0.


def test_fixture_query_uses_independent_latent_centroid_not_target_token_embedding(monkeypatch):
    from test_v19_spiking_language import tiny_core
    from tools.probes.deep_research_v_shared_cues import _fixture_case
    core=tiny_core()
    def forbidden(*args,**kwargs):raise AssertionError('target embedding must not construct fixture query')
    monkeypatch.setattr(core,'get_vec64',forbidden)
    q,label,memory=_fixture_case(core,42,0,0,2)
    assert q.shape==(64,) and label==memory==17 and torch.isfinite(q).all()

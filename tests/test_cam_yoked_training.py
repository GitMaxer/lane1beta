"""Phase IV native training exposure and alternative-aware free EOS contracts."""
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure,sha
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.research.cam_yoked_training import ExposurePlan,training_manifest,yoked_training_trial,begin_window
from ziwago.research.cam_eos_opportunities import score_eos_opportunities,summarize_eos_opportunities


@pytest.mark.parametrize('positions,windows,digest',[
    ((0,),((0,),),'a'*64),((0,),((2,)*6,),'a'*64),((0,1),((2,),),'a'*64),
    ((False,),((2,),),'a'*64),((0,),((True,),),'a'*64),((0,),((2,),),'wrong')])
def test_invalid_exposure_plan(positions,windows,digest):
    with pytest.raises(ValueError):ExposurePlan(positions,windows,digest)


def test_exposure_plan_immutable():
    p=ExposurePlan((0,1),((2,2),(2,)),'a'*64)
    with pytest.raises(FrozenInstanceError):p.positions=(0,)


def test_manifest_binds_full_training_source_and_reward():
    p=TokenizedDialogPair('train-source',[1],[2],1.0)
    def manifest(pair=p,modules=('spiking',),wave=1,query='native'):
        return training_manifest([pair],modules,wave,query)
    assert manifest()!=manifest(TokenizedDialogPair('train-source',[1],[2],2.0))
    assert manifest()!=manifest(TokenizedDialogPair('other-source',[1],[2],1.0))
    assert manifest()!=manifest(TokenizedDialogPair('train-source',[2],[1],1.0))
    assert manifest()!=manifest(modules=('spiking','hippocampus'))
    assert manifest()!=manifest(wave=2)
    assert manifest()!=manifest(query='consistent')
    with pytest.raises(ValueError):manifest(TokenizedDialogPair('train-source',[1],[2],1.,split='valid'))


def test_yoked_mismatched_training_manifest_rejects_before_ticks(tiny):
    c=configure(tiny,True);initial=sha(c);src=runtime_source_sha256()
    p=TokenizedDialogPair('declared',[1],[2]);changed=TokenizedDialogPair('other',[1],[2])
    digest=training_manifest([p],['spiking'],1,'native')
    with pytest.raises(ValueError,match='manifest'):
        with yoked_training_trial(c,mode='observe',positions=(0,1),training_sha256=digest,anchor_sha256=initial,
                                  source_sha256=src,disposable=True):
            assert begin_window(object(),0,True,0) is None
            c.train_wave_with_neuromodulator_reward([changed],training_modules=['spiking'])
    assert sha(c)==initial and begin_window(c,0,True,0) is None


def test_yoked_rejects_live_owner_wrong_anchor_or_plan(tiny):
    c=configure(tiny,True);initial=sha(c);src=runtime_source_sha256();p=TokenizedDialogPair('declared',[1],[2]);digest=training_manifest([p],['spiking'],1,'native')
    args=dict(mode='observe',positions=(0,1),training_sha256=digest,anchor_sha256=initial,source_sha256=src,disposable=True)
    for overrides in ({'disposable':False},{'anchor_sha256':'0'*64},{'mode':'sham'},{'source_sha256':'0'*64}):
        with pytest.raises(ValueError):
            with yoked_training_trial(c,**{**args,**overrides}):pass
    assert sha(c)==initial


def _core():
    return SimpleNamespace(eos_token_id=9,encode_text=lambda x:[int(t) for t in x.split()])


def _row(pos,prefix,eventful=True,winner=1,margin=-.1):
    return dict(position=pos,prefix=prefix,eventful=eventful,
                raw_eos=dict(available=eventful,eos_margin=margin if eventful else None,eos_rank=1 if winner==9 else 2,winner_token_id=winner))


def _generation(surface,finish,correct=False):
    return dict(surface_ids=surface,finish_reason=finish,content_exact=correct,completed_correct=correct and finish=='learned_eos')


def test_eos_opportunities_ambiguous_alternatives_and_silent_legal_continuation():
    r=score_eos_opportunities(_core(),('1','1 2'),[_row(0,[],False)],_generation([],'no_mesh_event'))
    assert r['unconditional_outcome']=='silent_onset' and r['summary']['continue']['reached']==1
    assert r['summary']['continue']['scored']==0 and r['rows'][0]['eos_margin'] is None
    r=score_eos_opportunities(_core(),('1','1 2'),[_row(0,[]),_row(1,[1],winner=9,margin=.2)],_generation([1],'learned_eos',True))
    assert r['unconditional_outcome']=='completed_correct' and r['rows'][1]['legal_class']=='ambiguous'
    assert r['rows'][1]['eos_margin'] is None and r['summary']['ambiguous']['scored']==0


def test_eos_opportunities_diverged_prefix_missing_and_legal_stop_score():
    r=score_eos_opportunities(_core(),('1',),[_row(0,[]),_row(1,[2],winner=9,margin=.2)],_generation([2],'learned_eos'))
    assert r['unconditional_outcome']=='diverged_eos' and r['rows'][1]['legal_class']=='diverged' and r['rows'][1]['eos_margin'] is None
    r=score_eos_opportunities(_core(),('1',),[_row(0,[]),_row(1,[1],winner=9,margin=.2)],_generation([1],'learned_eos',True))
    assert r['summary']['stop']['mean_eos_margin']==pytest.approx(.2) and r['summary']['stop']['eos_wins']==1
    a=summarize_eos_opportunities([{'eos_opportunities':r},{'eos_opportunities':{'available':False}}])
    assert a['case_count']==2 and a['unavailable_cases']==1 and a['unconditional_outcomes']=={'completed_correct':1}


def test_eos_correct_content_budget_not_completion_and_premature_eos():
    r=score_eos_opportunities(_core(),('1',),[_row(0,[])],_generation([1],'token_budget',True))
    assert r['unconditional_outcome']=='correct_content_budget_cutoff' and r['summary']['stop']['reached']==0
    r=score_eos_opportunities(_core(),('1',),[_row(0,[],winner=9,margin=.2)],_generation([],'learned_eos'))
    assert r['unconditional_outcome']=='premature_eos' and r['summary']['continue']['eos_wins']==1


def test_actual_native_yoked_factorial_training_and_eos_gate():
    from tools.probes.cam_native_phase4 import run_phase4
    result=run_phase4(17);arms=result['arms'];assert result['initial_restored'] and result['matched_window_tick_ids']
    assert result['release_permitted'] is False
    assert result['first_observed_event_divergence'] is None or result['first_observed_event_divergence']>result['first_held_credit']
    p=arms['pilot'];active=arms['yoked_active'];sham=arms['yoked_sham'];hold_eos=arms['yoked_hold_eos'];hold_content=arms['yoked_hold_content']
    for a in (active,sham,hold_eos,hold_content):
        assert a['training_physical_ticks']==p['training_physical_ticks']
        assert [r['frame_tick_ids'] for r in a['training_rows']]==[r['frame_tick_ids'] for r in p['training_rows']]
        assert a['posttraining_restored'] and a['training_updates']==sum(r['updated'] for r in a['training_rows'])
        for r in a['training_rows']:
            if r['recovery_credit_held']:
                assert r['direct_recovery'] and not r['first_window_eventful'] and not r['updated'] and r['held_weights_verified']
            elif r['first_window_eventful']:
                assert r['effective_credit_gain']==r['requested_credit_gain']
        for policy in ('free','recovery_free'):
            assert sum(a[policy]['eos_summary']['unconditional_outcomes'].values())==a[policy]['case_count']
    assert active['training_held_credit']==0 and sham['training_held_credit']>0
    assert all(r['target_is_eos'] for r in hold_eos['training_rows'] if r['recovery_credit_held'])
    assert all(not r['target_is_eos'] for r in hold_content['training_rows'] if r['recovery_credit_held'])
    assert hold_eos['training_held_credit']+hold_content['training_held_credit']>0


def test_actual_mismatched_physical_schedule_is_rejected_then_disposable_owner_restored(tiny):
    c=configure(tiny,False);initial=c.export_runtime_state();before=sha(c);src=runtime_source_sha256()
    p=TokenizedDialogPair('declared',[1],[2]);digest=training_manifest([p],['spiking'],1,'native')
    plan=ExposurePlan((0,1),((3,),(3,)),digest)  # actual full window is two ticks
    try:
        with pytest.raises(ValueError,match='Unmatched actual training exposure'):
            with yoked_training_trial(c,mode='active',positions=(0,1),training_sha256=digest,anchor_sha256=before,
                                      source_sha256=src,disposable=True,plan=plan):
                c.train_wave_with_neuromodulator_reward([p],training_modules=['spiking'])
    finally:c.load_runtime_state(initial,remove_missing_attributes=True)
    assert sha(c)==before and begin_window(c,0,True,0) is None

"""Phase VI contextual EOS benchmark and native training contrast contracts."""
from types import SimpleNamespace
import pytest
import torch

from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure,sha
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_fork_credit import ForkCreditPolicy,local_fork_error,fork_training_trial,fork_error_if_scoped
from ziwago.research.cam_fork_eval import ForkPair,admit_forks,score_fork_pairs


@pytest.mark.parametrize('bad',[dict(gain=True),dict(gain=1.1),dict(gain=-.1),dict(margin=float('nan')),dict(temperature=.01),dict(include_all_legal=1)])
def test_fork_credit_policy_bounds(bad):
    with pytest.raises(ValueError):ForkCreditPolicy(**bad)


@pytest.mark.parametrize('target,eos',[(2,2),(0,2)])
def test_local_margin_error_matches_autograd_and_only_two_columns(target,eos):
    logits=torch.tensor([.1,.7,.5,-.4],dtype=torch.float64,requires_grad=True)
    policy=ForkCreditPolicy(.5,.15,.5);ce=-torch.log_softmax(logits,0)[target]
    desired=target;comp=int(logits.detach().masked_fill(torch.arange(4)==eos,-torch.inf).argmax()) if target==eos else eos
    margin=policy.gain*policy.temperature*torch.nn.functional.softplus((policy.margin-logits[desired]+logits[comp])/policy.temperature)
    expected=-torch.autograd.grad(ce+margin,logits)[0]
    error=-torch.softmax(logits.detach(),0);error[target]+=1.
    adjusted,row=local_fork_error(logits.detach(),error,target,eos,policy)
    assert torch.allclose(adjusted,expected,atol=1e-14,rtol=0)
    assert torch.allclose((adjusted-error).sum(),torch.tensor(0.,dtype=torch.float64),atol=1e-14,rtol=0)
    assert torch.nonzero(adjusted-error).flatten().tolist()==sorted([desired,comp])
    assert row['aux_direction_l2']<=2**.5*policy.gain and row['applied']
    same,zero=local_fork_error(logits.detach(),error,target,eos,ForkCreditPolicy())
    assert same is error and not zero['applied'] and zero['aux_loss']==0
    assert fork_error_if_scoped(object(),logits,error,target,object()) is None


def test_local_error_rejects_nonfinite_or_wrong_geometry():
    with pytest.raises(ValueError):local_fork_error(torch.tensor([0.,float('nan')]),torch.zeros(2),0,1,ForkCreditPolicy(.5))
    with pytest.raises(ValueError):local_fork_error(torch.zeros(3),torch.zeros(2),0,1,ForkCreditPolicy(.5))


def _fake_core():return SimpleNamespace(encode_text=lambda x:[int(t) for t in x.split()],eos_token_id=9,
                 spiking_language_loop=SimpleNamespace(token_ids=list(range(10))),dendritic_plateau_readout=SimpleNamespace(max_pos=10))


def _pair():return ForkPair('p','f',GenerationCase('s','f','3 1 2',('1',)),GenerationCase('g','f','4 1 2',('1 2',)))


@pytest.mark.parametrize('go',[GenerationCase('g','f','4 1',('1 2',)),GenerationCase('g','f','3 1 2',('1 2',)),
                               GenerationCase('g','f','4 1 2',('2 1',)),GenerationCase('g','f','4 1 2',('1 9',)),
                               GenerationCase('g','f','4 1 2',('1 2','1'))])
def test_invalid_fork_inventory(go):
    p=_pair()
    with pytest.raises(ValueError):admit_forks(_fake_core(),[ForkPair(p.pair_id,p.family_id,p.stop,go)])


def _row(case,prefix,kind,available,margin,correct):
    return dict(case_id=case,family_id='f',completed_correct=correct,observed_output='answer',finish_reason='learned_eos',
                raw_decisions=[dict(query_sha256='q'+case,raw_logits_sha256='l'+case)],
                eos_opportunities=dict(available=True,teacher_forced=False,rows=[dict(position=len(prefix),prefix=prefix,legal_class=kind,eventful=available,
                score_available=available,eos_margin=margin,eos_selected=(margin>0 if available else None))]))


def test_paired_fork_requires_both_reached_and_opposite_strict_signs():
    d=admit_forks(_fake_core(),[_pair()]);s=_row('s',[1],'stop',True,.2,True);g=_row('g',[1],'continue',True,-.3,True)
    r=score_fork_pairs(d,[s,g]);assert r['both_correct']==r['both_opposite_signs']==r['both_eventful']==1
    assert r['mean_paired_margin_difference']==pytest.approx(.5) and r['position_only_both_correct_upper_bound']==0
    g['eos_opportunities']['rows'][0]['eos_margin']=0.;assert score_fork_pairs(d,[s,g])['both_opposite_signs']==0
    g=_row('g',[1],'continue',False,None,False);r=score_fork_pairs(d,[s,g])
    assert r['both_reached']==1 and r['both_eventful']==0 and r['mean_paired_margin_difference'] is None
    g=_row('g',[2],'diverged',True,.3,False);r=score_fork_pairs(d,[s,g]);assert r['both_reached']==0 and r['conditional_opposite_sign_fraction'] is None


def test_training_scope_wrong_manifest_refused_before_any_native_update(tiny):
    c=configure(tiny,True);a=TokenizedDialogPair('train',[1,3],[2]);b=TokenizedDialogPair('train',[1,4],[2,5]);pairs=[a,b];before=sha(c)
    source=runtime_source_sha256();manifest=training_manifest(pairs,['spiking'],1,'native')
    with pytest.raises(ValueError,match='manifest'):
        with fork_training_trial(c,policy=ForkCreditPolicy(.5),train_pairs=pairs,fork_indices=[(0,1)],training_sha256=manifest,
                                  anchor_sha256=before,source_sha256=source,disposable=True):
            c.train_wave_with_neuromodulator_reward([TokenizedDialogPair('other',[1,3],[2]),b],training_modules=['spiking'])
    assert sha(c)==before


def test_actual_native_fork_and_full_local_credit_scope_uses_matched_physical_clock():
    from tools.probes.cam_native_phase6 import run_phase6
    r=run_phase6(17,repetitions=1,arms=('ce_active','contrast_all_active'))
    assert r['initial_restored'] and not r['release_permitted'] and r['training_fork_pairs']==4
    a,b=r['arms']['ce_active'],r['arms']['contrast_all_active']
    assert a['training_physical_ticks']==b['training_physical_ticks']
    assert [x['frame_tick_ids'] for x in a['training_rows']]==[x['frame_tick_ids'] for x in b['training_rows']]
    assert not any(x.get('applied') for x in a['fork_credit'])
    assert any(x.get('applied') for x in b['fork_credit'])
    assert any(x.get('applied') and not x['matched_fork'] for x in b['fork_credit'])
    assert len(b['fork_credit'])==r['training_targets']
    for arm in (a,b):
        for level,n in [('dev',2),('reserve',4)]:
            x=arm[level];assert x['paired_free']['pair_count']==n and x['anchor_restored'] and x['historical_teacher']['teacher_forced']
            assert all(row['paired_margin_difference'] is None for row in x['paired_free']['rows'] if not row['both_eventful'])

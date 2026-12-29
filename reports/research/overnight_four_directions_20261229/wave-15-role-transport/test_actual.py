"""Regression checks of archived actual native receipts, not duplicate experiments."""
import json,math
from pathlib import Path
import pytest
from summarize import summary,compare_replay,first
from followups import role,credit
D=Path(__file__).parent
def run(f):return json.loads((D/f).read_text())['result']
@pytest.mark.parametrize('seed',[175,176,177,178,179])
def test_actual_native_guard_and_full_vocab(seed):
    r=run(f'live_{seed}.json');s=summary(r);stock=s['arms']['stock']
    for name in ('guard','head','head_disjoint','head_gain'):
        a=s['arms'][name];assert a['known_recall']==a['known_vote']==a['known']
        assert a['negative_recall']==a['negative_vote']==a['wrong_recall']==a['wrong_vote']==0
    assert all(x['distributions'][0]['vocab_size']==50257 for x in r['queries'])
    assert all(s['matched'][k]['same_prep']==2*s['matched'][k]['n'] for k in s['matched'])
    assert stock['correct_first']==s['arms']['head']['correct_first']==0
@pytest.mark.parametrize('seed',[175,176])
def test_instrumentation_replay(seed):
    a=run(f'control_{seed}.json');b=run(f'live_{seed}.json')['control']
    assert compare_replay(a,b)==dict(passed=10,training_exact=True)
def test_independent_lexical_control_gate():
    s={i:summary(run(f'live_{i}.json')) for i in (175,176,177,178,179)}
    assert all(not x['control_native']['passed'] for x in s.values())
    assert s[176]['calibration']['after']==5 and not s[176]['calibration']['accepted']
    for i in (175,177,178,179):assert s[i]['calibration']['accepted'] and s[i]['calibration']['after']==6
    assert s[177]['post_controls']['correct']==0
    for i in (175,178,179):assert s[i]['post_controls']['correct']==2
def test_actual_signal_reaches_full_mesh():
    ss=[summary(run(f'live_{i}.json')) for i in (175,176,177,178,179)]
    assert sum(x['matched']['memory_off→guard']['opposite_margin_improved'] for x in ss)==42
    assert sum(x['matched']['memory_off→guard']['physical_decoder_mesh_changed'] for x in ss)==42
    r=ss[1];assert r['arms']['head']['preference']==9 and r['arms']['head']['eos_first']==9
def test_current_position_head_never_new_vote():
    for seed in (175,176,177,178,179):
        d=run(f'live_{seed}.json')
        for q in d['queries']:
            p=first(q)
            for x in p['evidence']:
                assert set(x['head'])<=set(x['votes'])
                assert all(x['head'][t]<=x['votes'][t]+1e-8 for t in x['head'])
            if q['target'] is not None and q['arm']=='head':
                assert all(str(50256) not in x['head'] for x in p['evidence'])
def test_projector_restore_same_state():
    r=run('retention.json');g=r['groups']
    assert g[0]['arm']=='post_joint' and g[0]['control'][0]['decision']==[50256]
    assert g[1]['control'][0]['decision'][0]==2266 and g[1]['control'][1]['decision']==[4171,50256]
    assert g[1]['control'][0]['finish']=='no_mesh_event'
    for k in (1,2):
        assert all(x['rows'][0]['features']==y['rows'][0]['features'] for x,y in zip(g[0]['control'],g[k]['control']))
    assert r['drift']['supported_norm']>100*r['drift']['unsupported_norm']
def test_head_control_calibration_no_role_labels():
    r=run('headcal/live_175.json');h=r['head_calibration']
    assert h['accepted'] and h['obs_count']==48 and sum(x['positive'] and x['fresh'] for x in h['valid'])==24
    assert all(x['correct'] for x in h['post'])
    assert summary(r)['arms']['head']['correct_first']==0
def test_partial_calibration_frozen_and_holdout():
    r=json.loads((D/'credit_calibration.json').read_text());assert r['selected_alpha']==.75
    assert [x['correct'] for x in r['rows']]==[3,6,6]
    for f in ('credit_175_a0.75.json','credit_176_a0.75.json'):
        d=credit(run(f));assert d['completed']==6 and d['prior_margin_mean']<0
@pytest.mark.parametrize('seed',[175,176,180])
def test_full_residual_current_restore(seed):
    r=credit(run(f'credit_{seed}_restore.json'))
    assert r['accepted'] and r['completed']==6 and r['prior_erosion_count']==0 and abs(r['prior_margin_mean'])<1e-5
    assert .9<=r['current_dot_ratio_mean']<=1.00001
def test_disjoint_native_baseline_no_lexical_generation():
    r=credit(run('credit_180_a0.0.json'));assert r['completed']==0 and r['first_correct']==0
def test_unscaled_orthogonalization_has_termination_cost():
    assert credit(run('credit_175.json'))['completed']==0
    assert credit(run('credit_176.json'))['completed']==3
@pytest.mark.parametrize('seed,correct',[ (175,5),(176,6)])
def test_actual_credit_role_transfer(seed,correct):
    r=run(f'credit_role_{seed}.json');s=role(r)
    assert r['eligible'] and r['training']['sll']==0 and r['training']['projector_before']==r['training']['projector_after']
    assert s['arms']['stock']['completed']==3 and s['arms']['head']['completed']==correct
    assert s['arms']['head']['known_recall']==6 and s['arms']['head']['negative_recall']==s['arms']['head']['negative_vote']==0
    assert s['arms']['head']['negative_decoder']==5
def test_restricted_fullmean_detached_no_role_order_change():
    r=json.loads((D/'restricted_probe.json').read_text())['runs']
    for s in r:
        assert s['subset_match']==0
        assert all(max(x['delta'])-min(x['delta'])<2e-5 for x in s['rows'])
def test_disjoint_actual_public_interval_credit_transfer():
    r=run('credit_role_180.json');s=role(r)
    assert r['eligible'] and r['event_mode'] and r['training']['sll']==0
    assert r['training']['projector_before']==r['training']['projector_after']
    assert s['arms']['stock']['completed']==s['arms']['memory_off']['completed']==2
    assert s['arms']['head']['completed']==s['arms']['head']['known_recall']==4
    assert s['arms']['head']['negative_recall']==s['arms']['head']['negative_vote']==0
    assert s['arms']['head']['negative_decoder']==4
    for w in r['owners']:
        a,b=w['history'];assert a['end']+1==b['start'] and b['end']+1==w['onset']

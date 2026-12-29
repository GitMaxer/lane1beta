"""Archived actual trajectory controls, not synthetic proof of learning."""
import json,hashlib
from pathlib import Path
import pytest
import torch
from summarize import sequence,trajectory,recovery,retention,teacher_position,alignment
D=Path(__file__).parent
def run(f):return json.loads((D/f).read_text())['result']
def test_fixed_calibration_not_relabelled():
    c=json.loads((D/'calibration.json').read_text());assert c['selected']=='native' and not c['passed'] and c['diagnostic_only']
    assert [x['complete'] for x in c['rows']]==[3,0,0,2]
@pytest.mark.parametrize('f',['sequence_181_span_all.json','sequence_182_span_trust.json','sequence_183_span_all.json'])
def test_content_order_is_not_complete_sequence(f):
    r=sequence(run(f));assert r['final']['content_correct']==6 and r['final']['complete']<6
def test_actual_bank_span_control_acquisition():
    r=sequence(run('sequence_182_bank_span.json'));b=sequence(run('sequence_182_native.json'))
    assert r['final']['complete']==6 and b['final']['complete']==0
    assert r['geometry']['eos']['bank_pairs']>0 and r['geometry']['content']['bank_pairs']>0
def test_ordered_prefix_early_checkpoint():
    r=sequence(run('early/sequence_184_span_trust_prefix.json'));late=sequence(run('sequence_184_span_trust_prefix.json'))
    assert r['waves']==4 and r['final']['complete']==6 and late['final']['complete']==0
    assert late['teacher']['source_first_parity']==6
def test_native_recovery_actual_full_trajectory():
    r=recovery(run('recovery.json'));assert r['groups']['0']['complete']==0
    for v in ('1','2','4'):assert r['groups'][v]['complete']==6 and r['groups'][v]['ticks']==140
def test_same_checkpoint_retention_restore():
    r=retention(run('retention.json'));assert r['groups']['late_native']['complete']==0
    assert r['groups']['late_restore_w']['complete']==0 and r['groups']['late_recovery']['complete']==5
    assert r['groups']['full_early_restore']['complete']==6
@pytest.mark.parametrize('f',['sequence_181_span_trust.json','sequence_182_span_trust.json','sequence_184_span_trust.json'])
def test_geometry_trust_actual_current_credit(f):
    r=sequence(run(f))
    assert r['geometry']['eos']['projected']>0 and r['geometry']['eos']['min_self_ratio']>.99999
    assert r['geometry']['content']['min_self_ratio']>.99999
@pytest.mark.parametrize('f',['guard_181_span_all.json','guard_182_span_trust.json'])
def test_actual_native_lease_control(f):
    r=trajectory(run(f));assert r['arms']['lease']['complete']==r['arms']['stock']['complete']
    assert r['arms']['lease']['negative_source']==r['arms']['lease']['negative_positive']==0
@pytest.mark.parametrize('f',['position_182_standard.json','position_184_early.json','position_184_recovery.json','position_182_standard_mix.json'])
def test_actual_position_receipts_and_owner_scope(f):
    r=run(f);assert r['eligible'] and r['training']['sll']==0 and r['training']['projector_before']==r['training']['projector_after']
    for w in r['owners']:
        ps=r['positions'][str(w['eid'])];assert len(ps)==len(w['response'])
        for i,p in enumerate(ps):
            assert p['certified'] and p['prefix']==w['response'][:i] and p['receipt']['target_token_id']==w['response'][i]
            assert p['prediction_sha']==hashlib.sha256(torch.tensor(p['prediction'],dtype=torch.float32).numpy().tobytes()).hexdigest()
    a=trajectory(r)['arms']['position_lease'];assert a['source_correct']==6 and a['negative_source']==a['negative_positive']==0
def test_actual_two_token_transfer_not_full_generalization():
    r=trajectory(run('position_182_standard.json'))['arms']
    assert r['stock']['complete']==2 and r['guard']['complete']==3 and r['position_lease']['complete']==4
    assert r['position_lease']['experimental_counts']['experimental_lease_positive']==4
def test_actual_three_token_transfer_negative_and_narrow_rescue():
    early=trajectory(run('position_184_early.json'))['arms'];late=trajectory(run('position_184_recovery.json'))['arms']
    assert early['position_lease']['complete']==0 and late['position_lease']['complete']==1
    assert late['guard']['complete']==0 and late['position_lease']['negative_positive']==0
def test_mix_not_improved_actual_sequences():
    r=trajectory(run('position_182_standard_mix.json'))['arms'];assert r['position_mix']['complete']==r['position_lease']['complete']==4
def test_prefix_actual_detached_not_universal():
    r=json.loads((D/'prefix_geometry.json').read_text())
    assert r['physical_ticks']==0 and all(x['ordered_unique']==120 and x['last_only_unique']==3 for x in r['runs'])
def test_actual_teaching_alignment_retention():
    r=alignment(run('alignment.json'));a,b=r['groups']
    assert a['controls']['complete']==0 and b['controls']['complete']==2
    assert a['arms']['stock']['complete']==0 and b['arms']['lease']['complete']==2
def test_actual_teacher_position_censored_free_vs_given_prefix():
    from summarize import teacher_position
    r=teacher_position(run('position_teacher.json'));z=r['arms']
    assert all(v['argmax_correct']==10 and v['all_teacher_correct']==2 for v in z.values())
    assert z['position_lease']['ordinal']['2']['lease_positive']==4
    assert sum(v['owner_top1'] for v in z['position_lease']['ordinal'].values())==0
def test_exact_alignment_replay_no_gain_same_mix():
    a=run('alignment.json');b=run('alignment_mix.json')
    for x,y in zip(a['groups'],b['groups']):
        assert x['training']==y['training'] and x['projector_sha']==y['projector_sha']
        p={(q['i'],q['arm']):q for q in x['queries']};z={(q['i'],q['arm']):q for q in y['queries']}
        for k,r in p.items():
            assert r['decoder']==z[k]['decoder']
            assert [v['full_logit_sha'] for v in r['distributions']]==[v['full_logit_sha'] for v in z[k]['distributions']]
    s=alignment(b);assert s['groups'][1]['arms']['lease_mix']['complete']==s['groups'][1]['arms']['lease']['complete']==2

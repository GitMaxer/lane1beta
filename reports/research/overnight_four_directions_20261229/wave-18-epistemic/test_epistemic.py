"""Actual archived evidence and fail-closed provenance tests, not synthetic answer metrics."""
import collections,copy,json,math
from pathlib import Path
import pytest
from receipt import classify
from metrics import panel,calibrate
from layout import raw
from event_receipt import valid_event,event_key
D=Path(__file__).parent
PIN='4aa429014f4a06ddc96b5140081389e98d477b6b';DIGEST='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
V={i:t for t,i in json.loads((D.parent/'lane-web-r2-assets/data/gpt2/vocab.json').read_text()).items()};EOS=50256

def load(name):
    z=json.loads((D/(name+'.json')).read_text());assert z['source']==PIN and z['runtime_source_sha256']==DIGEST;return z['result']
def counts(r):
    z=collections.Counter(o['source'] for o in r['owners']);z.update(('emit direction ' if r['seed']==180 else 'emit ordered literal ')+x['word'] for x in r['base']['cases']);return z

@pytest.mark.parametrize('name',['epistemic_193','epistemic_194','source_193','source_194','public_180','action_193','action_194','feedback_193','feedback_194','meta_193','meta_flag_193','meta_flag_194','residual_193','residual_194','meta_live_193','meta_live_194'])
def test_actual_native_receipts(name):
    if not (D/(name+'.json')).exists():pytest.skip('unarchived optional experiment')
    r=load(name);ss=counts(r);assert r['projector_before']==r['projector_after'] and all(x['sll']==0 for x in r['owners'])
    for q in r['queries']:
        z=classify(q,ss);ids=q['decoder'];eos_ok=bool(ids and ids[-1]==EOS);b=raw(V,ids[:-1] if eos_ok else ids);assert b.hex()==q['produced_bytes_hex'] and eos_ok==q['observed_eos']
        if q['kind'] in ('known','lexical'):assert q['byte_complete']==(b==raw(V,q['expected'][:-1]) and eos_ok)
        assert not z['clarification_action'] and not z['grounding_enforced']
        assert len(q['events'])==q['ticks']==len(q['consumed']) and [x['tick'] for x in q['events']]==[x['tick'] for x in q['consumed']]
        if q['arm']=='position_lease' and q['kind']=='known':assert z['source']['owner']==q['expected_owner']
        if q['arm']=='position_lease' and q['kind']=='negative':assert z['source']['owner'] is None and not z['all_positions_supported'] and all(not e['votes'] and not e['head'] for d in q['distributions'] for e in d['evidence'])
        if z['all_positions_supported']:assert q['kind']=='known' and q['byte_complete']

@pytest.mark.parametrize('seed',[193,194])
def test_motor_chemical_source_invariant(seed):
    r=load(f'epistemic_{seed}');groups=collections.defaultdict(list)
    for q in r['queries']:groups[q['i']].append(q)
    for g in groups.values():
        q0=next(q for q in g if q['arm']=='position_lease' and q['chemical']=='stock' and q['son_mode']=='stock');e0=[e for e in q0['events'] if e['phase']=='source']
        for q in g:
            if q['arm']!='position_lease':continue
            es=[e for e in q['events'] if e['phase']=='source'];assert len(es)==len(e0)==2 and all(all(x[k]==y[k] for k in ('input','ec','dg','ca3','context','mesh','scalar')) for x,y in zip(e0,es))
            if q['chemical']!='stock':
                assert len(q['chem_pulses'])==len(q['distributions']);field=q['chemical'].split('_')[0]
                for p in q['chem_pulses']:
                    assert p['pos'] is not None and p['field']==field and p['after'] in (.125,.875)
                    x=next(e for e in q['events'] if e['tick']==p['tick']+1);assert abs(x['consumed'][field]-p['after'])<.08
            if q['son_mode']=='drive_low':assert all(z['actual']==.15 for z in q['son_resets']) and q['decoder']==q0['decoder']

@pytest.mark.parametrize('seed',[193,194])
def test_source_pulse_and_recovery_native(seed):
    r=load(f'source_{seed}');g=collections.defaultdict(list)
    for q in r['queries']:g[q['i']].append(q)
    for qs in g.values():
        a=qs[0];warm=[e for e in a['events'] if e['phase']=='warm'];assert a['chemical']=='stock' and a['extra_windows']==0
        for q in qs[1:]:
            if q['chemical'].startswith('source_'):
                assert len(q['chem_pulses'])==1 and q['chem_pulses'][0]['pos'] is None
                p=q['chem_pulses'][0];x=next(e for e in q['events'] if e['tick']==p['tick']+1);assert x['phase']=='source' and abs(x['consumed'][p['field']]-p['after'])<.08
            w=[e for e in q['events'] if e['phase']=='warm'];assert w==warm
            if q['kind']=='known':assert q['lease_owner']==q['expected_owner']

@pytest.mark.parametrize('seed',[193,194])
def test_typed_and_untyped_actual_action_gate(seed):
    r=load(f'action_{seed}');g=collections.defaultdict(list)
    for q in r['queries']:g[q['i']].append(q)
    for qs in g.values():
        a,b=qs;assert a['decoder']==b['decoder'] and a['generation_ticks']==b['generation_ticks']
        for q in qs:
            x=q['action_probe'];cert=classify(q,counts(r));assert cert==x['receipt'] and x['ticks']==q['ticks']-q['generation_ticks']
            eligible=cert['all_positions_supported'] if x['mode']=='typed' else cert['actual_content_tokens']>0 and cert['completion']=='learned_eos';assert x['eligible']==eligible and x['evidence']==[float(eligible),0,0,0,0,0,0]
            assert bool(x['outcome']['committed'])==eligible
            if eligible:assert x['outcome']['action']==0 and x['cancel'] is not None and x['ticks']>0
            else:assert x['outcome']['selection_status']=='budget_exhausted' and x['ticks']==64 and x['cancel'] is None

@pytest.mark.parametrize('seed',[193,194])
def test_typed_feedback_actual_rule(seed):
    r=load(f'feedback_{seed}');g=collections.defaultdict(list)
    for q in r['queries']:g[q['i']].append(q)
    for a,b in g.values():
        assert a['feedback']=='stock' and b['feedback']=='typed';assert len(b['feedback_rows'])==b['ticks']
        for z in b['feedback_rows']:
            n,at=z['novelty_before'],z['attention_before']
            if z['phase']=='decoder':
                if z['reason']=='unknown':n=max(n,.5 if z['source_seen'] else .25)
                elif z['reason']=='ambiguous':at=max(at,.75)
            assert n==z['novelty_after'] and at==z['attention_after']
        if b['expected'] is not None:assert a['decoder']==b['decoder'] and [d['full_logit_sha'] for d in a['distributions']]==[d['full_logit_sha'] for d in b['distributions']]

@pytest.mark.parametrize('seed',[193,194])
def test_meta_exact_shadow_replay_and_measurement_availability(seed):
    r=load(f'meta_flag_{seed}');f=r['captured_training_frames'];assert len(f)==432 and [x['tick'] for x in f]==list(range(1,433))
    assert r['actual_final_meta']==r['stock_replay']['final'];assert r['scale']==1.6369
    for a,b in zip(f,r['shadow_replay']['rows']):
        assert a['measurement_available']==(a['apical_available']>0 and a['somatic_available']>0) and b['effective_learn']==(a['learn'] and a['measurement_available'])
        if a['measurement_available']:assert abs(b['error']-a['raw_total']/(r['scale']+a['raw_total']))<1e-12
    assert sum(x['measurement_available'] for x in f)==288
    for q in r['queries']:
        for e,stock in zip(q['events'],q['shadow_stock']):assert not e['meta_phys']['measurement_available'] and e['meta_phys']['raw_total']==0 and abs(e['meta_phys']['confidence']-stock['confidence'])<1e-6

def test_real_public_context_intervals():
    r=load('public_180');assert len(r['owners'])==6
    for x in r['owners']:assert event_key(x['history'],x['onset'],V) is not None and all(valid_event(e,V) for e in x['history'])
    for q in r['queries']:
        assert all(valid_event(e,V) for e in q['history'])
        if q['kind']=='known':assert event_key(q['history'],q['onset'],V) is not None
        if q['context_kind']=='gap':assert event_key(q['history'],q['onset'],V) is None

def test_threshold_calibration_uses_only_training_seed():
    a,b=[panel(load(f'epistemic_{s}')) for s in (193,194)];flt=lambda qs:[q for q in qs if q['kind']!='lexical' and q['arm']=='position_lease' and q['chemical']=='stock' and q['son_mode']=='stock']
    z=calibrate(flt(a),flt(b));assert all(x['cal']['negative_accepted']==0 for x in z.values());assert z['ca3_resonance']['heldout']['known_accepted']==0 and z['meta_source_confidence']['heldout']['known_accepted']==0

@pytest.mark.parametrize('mutation',['source_ids','lease','head','prefix','trace','terminal','expected'])
def test_receipt_mutation_or_expected_label_independence(mutation):
    r=load('epistemic_194');q=copy.deepcopy(next(q for q in r['queries'] if q['kind']=='known' and q['arm']=='position_lease' and q['chemical']=='stock' and q['son_mode']=='stock'));c=counts(r);base=classify(q,c);assert base['all_positions_supported']
    if mutation=='source_ids':next(x for x in q['calls'] if x['phase']=='source' and x['top_k']==5)['chosen']['top_episode_ids']=[]
    elif mutation=='lease':q['lease_owner']=999
    elif mutation=='head':q['distributions'][0]['evidence'][0]['head']={}
    elif mutation=='prefix':q['distributions'][1]['prefix']=[999]
    elif mutation=='trace':q['epistemic']['token_evidence_trace'][0]['decision']['selected_token_id']=42
    elif mutation=='terminal':q['epistemic']['generation_finish_reason']='no_mesh_event'
    else:q['expected']=[999];q['expected_owner']=999;q['kind']='negative'
    if mutation in ('prefix','trace','terminal'):
        with pytest.raises(ValueError):classify(q,c)
    elif mutation=='expected':assert classify(q,c)==base
    else:assert not classify(q,c)['all_positions_supported']

@pytest.mark.parametrize('seed',[193,194])
def test_residual_causal_receipt_and_receiver(seed):
    if not (D/f'residual_{seed}.json').exists():pytest.skip('unarchived optional experiment')
    r=load(f'residual_{seed}')
    for q in r['queries']:
        events={e['tick']:e for e in q['events']};assert len(q['receivers'])==q['ticks']
        for e in q['events']:
            assert e['receiver']['tick']==e['tick'] and not e['receiver']['learn'];z=e['prediction_residual'];assert z['tick']==e['tick'] and z['active'] and len(z['active'])==len(z['values']);assert abs(z['mean']-sum(z['values'])/len(z['values']))<1e-6
        for f in q['feedback_rows']:
            if q['feedback']=='residual' and f['phase']=='decoder':
                assert f['residual_tick']==f['tick']-1;z=events[f['residual_tick']]['prediction_residual'];assert not z['fep_available'] and f['residual_mean']==z['mean'] and f['novelty_after']==max(f['novelty_before'],z['mean'])

@pytest.mark.parametrize('seed',[193,194])
def test_live_meta_readout_restored(seed):
    if not (D/f'meta_live_{seed}.json').exists():pytest.skip('unarchived optional experiment')
    r=load(f'meta_live_{seed}');assert r['actual_meta_restored']=={k:r['actual_final_meta'][k] for k in ('w_out','b_out')};assert r['projector_before']==r['projector_after']
    by=collections.defaultdict(list)
    for q in r['queries']:by[q['i']].append(q)
    for a,b in by.values():
        assert a['meta_mode']=='stock' and b['meta_mode']=='normalized';assert b['action_probe']['eligible']==classify(b,counts(r))['all_positions_supported']

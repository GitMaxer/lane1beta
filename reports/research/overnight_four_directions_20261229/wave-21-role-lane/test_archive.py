"""Verify actual matched native source frames, cue delivery, owner authority and learning receipts."""
import collections,json,os
from pathlib import Path
import pytest,numpy as np
ROOT=Path(__file__).parent
FILES=[f'lane_{s}_{m}.json' for s in (193,194) for m in ('off','canonical','factor')]
if os.environ.get('WAVE21_FRESH')=='1':FILES+=['lane_192_off.json','lane_192_factor.json']
if os.environ.get('WAVE21_CODEC')=='1':FILES+=['codec_193.json','codec_194.json']
if os.environ.get('WAVE21_HISTORY')=='1':FILES+=['history_lane_180_none_public.json','history_lane_193_off.json','history_lane_193_factor.json']
@pytest.fixture(scope='module',params=FILES)
def archive(request):
 p=ROOT/request.param;assert p.exists(),str(p);z=json.loads(p.read_text());assert z['source']=='4aa429014f4a06ddc96b5140081389e98d477b6b' and z['runtime_source_sha256']=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71';return request.param,z['result']

def groups(r):
 for stage in ('baseline_zero','before','after'):
  g=collections.defaultdict(list)
  for q in r.get(stage,[]):g[q['i']].append(q)
  yield stage,g

def test_actual_matched_source_and_motor_delivery(archive):
 _,r=archive
 for stage,g in groups(r):
  for row in g.values():
   off=next(q for q in row if q['source_mode']=='off');reference=[x for x in off['events'] if x['phase']=='source'];assert len(reference)==2
   for q in row:
    source=[x for x in q['events'] if x['phase']=='source'];assert len(source)==2 and q['prep_stats']==off['prep_stats'] and q['history']==off['history'] and all(all(x[k]==y[k] for k in ('input','ec','dg','ca3','context','mesh')) for x,y in zip(reference,source));assert q['lease_owner']==off['lease_owner']
    for d in q['distributions']:
     assert d['vocab_size']==50257 and d['input']==d['transmissions'][-1]['post_sha'];assert any(z['position']==d['pos'] and z['prefix']==d['prefix'] and z['mixed_sha']==d['transmissions'][-1]['pre_sha'] for z in q['lane_physical'])
    if q['kind']=='negative':assert q['lease_owner'] is None and not q['provenance']['all_positions_supported'] and all(not e['head'] for d in q['distributions'] for e in d['evidence'])
    elif q['kind']=='known':assert q['lease_owner']==q['expected_owner']

def test_exact_no_cue_for_unresolved_and_lexical(archive):
 _,r=archive
 for _,g in groups(r):
  for row in g.values():
   off=next(q for q in row if q['source_mode']=='off')
   for q in row:
    if q['context_kind'] not in ('lexical','gap','unrecognized_negation','text_witness_conflict','missing_role','duplicate_role','wrong_participant'):continue
    assert all(not z['active'] for z in q['lane_observations']) and all(not z['active'] and z['mixed_sha']==z['native_mix_sha'] for z in q['lane_physical'])
    assert q['decoder']==off['decoder'] and [d['full_logit_sha'] for d in q['distributions']]==[d['full_logit_sha'] for d in off['distributions']]

def test_actual_frame_alias_and_reversal(archive):
 name,r=archive
 for stage,g in groups(r):
  rows=[q for qs in g.values() for q in qs];m=collections.defaultdict(list)
  for q in rows:
   for z in q['lane_observations']:
    if z['active']:m[(q['source_mode'],tuple(z['frame']))].append(z['cue_vector'])
  for (mode,frame),values in m.items():
   assert all(np.array_equal(values[0],x) for x in values[1:]);rev=(frame[0],frame[2],frame[1])
   if (mode,rev) in m:
    if mode=='bag':assert np.allclose(values[0],m[(mode,rev)][0],atol=1e-7)
    elif mode in ('factor','factor_reverse'):assert not np.array_equal(values[0],m[(mode,rev)][0])
    elif mode in ('canonical','canonical_reverse') and r['seed']==194 and frame[0]=='follow':assert np.array_equal(values[0],m[(mode,rev)][0]) # observed exact collision, not presumed separation
   if mode in ('canonical','factor') and (mode+'_reverse',rev) in m:
    assert np.array_equal(values[0],m[(mode+'_reverse',rev)][0])
  if name.startswith('history') and rows:
   pairs=[q for q in rows if q['context_kind']=='same_text' and q['source_mode']=='off'];assert len(pairs)==2 and pairs[0]['source']==pairs[1]['source']==r['same_final_text'] and pairs[0]['history']!=pairs[1]['history'] and pairs[0]['lease_owner']!=pairs[1]['lease_owner']

def test_actual_training_observed_only(archive):
 name,r=archive;t=r.get('training')
 if not t:return
 assert len(t['lessons'])==8 and sum(z['sll'] for z in t['lessons'])==len(t['updates'])==r['sll']-r['base']['sll']
 assert all(z['module_updates'].get('hippocampus',0)==0 for z in t['lessons'])
 assert len(t['lane_observations'])==8 and all(z['frame'] is not None and z['source_sha'] and 'target' not in z for z in t['lane_observations'])
 mode=r.get('mode',r.get('train_mode'));assert all(z['active']==(mode!='off') for z in t['lane_observations'])
 assert all(z['active']==(mode!='off') for z in t['lane_physical'])
 if name.startswith('lane_') and not r.get('fresh'):
  prior=json.loads((ROOT.parent/'overnight-wave20-role-credit'/f'credit_{r["seed"]}_protected.json').read_text())['result'];before=[q for q in r['before'] if q['source_mode']=='off' and q['i']<11];assert len(before)==11
  for x,y in zip(before,prior['before']):assert x['decoder']==y['decoder'] and [d['full_logit_sha'] for d in x['distributions']]==[d['full_logit_sha'] for d in y['distributions']]

@pytest.mark.parametrize('seed',[193,194])
def test_actual_native_codec_reversal(seed):
 if os.environ.get('WAVE21_CODEC')!='1':return
 r=json.loads((ROOT/f'codec_{seed}.json').read_text())['result'];g={tuple(z['frame']):z for z in r['geometry_audit']};frames=[f for f in g if f[0]=='follow' and (f[0],f[2],f[1]) in g];assert len(frames)==2;x=g[frames[0]];y=g[frames[1]]
 assert x['frame']!=y['frame'] and x['factor_pre_sha']!=y['factor_pre_sha'];assert all(len(z['canonical_pre'])==len(z['canonical_post'])==64 for z in g.values())
 if seed==194:assert x['canonical_post_sha']==y['canonical_post_sha'] and any(t['partial_utf8'] for t in x['tokens']+y['tokens'])

def test_fresh_matched_replay():
 if os.environ.get('WAVE21_FRESH')!='1':return
 a=json.loads((ROOT/'lane_192_off.json').read_text())['result'];b=json.loads((ROOT/'lane_192_factor.json').read_text())['result'];assert a['base']==b['base'] and a['owners']==b['owners'] and all(q['complete'] for q in a['base']['free']);assert len(set(x['alternative'][1] for x in a['base']['cases']))==2
 for x,y in zip(a['before'],[q for q in b['before'] if q['source_mode']=='off']):assert x['source']==y['source'] and x['decoder']==y['decoder'] and [d['full_logit_sha'] for d in x['distributions']]==[d['full_logit_sha'] for d in y['distributions']]

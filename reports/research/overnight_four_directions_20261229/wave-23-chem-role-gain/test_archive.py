"""Actual matched simulated ACh receipt and bounded role-gain control."""
import collections,json,math
from pathlib import Path
import pytest
from summarize import first
ROOT=Path(__file__).parent
FILES=['chem_193.json','chem_194.json','chem_180_public.json']
@pytest.fixture(scope='module',params=FILES)
def archive(request):
 z=json.loads((ROOT/request.param).read_text());assert z['source']=='4aa429014f4a06ddc96b5140081389e98d477b6b';r=z['result'];return r

def groups(r):
 g=collections.defaultdict(dict)
 for q in r['queries']:g[q['i']][(q['pulse'],q['source_mode'])]=q
 return g

def source(q):return [z for z in q['events'] if z['phase']=='source']

def test_actual_source_authority_and_exact_projection(archive):
 for row in groups(archive).values():
  assert len(row)==9;off=row['natural','none'];s=source(off)
  for q in row.values():
   t=source(q);assert q['history']==off['history'] and q['prep_stats']==off['prep_stats'] and q['lease_owner']==off['lease_owner'] and len(s)==len(t)==2 and all(all(x[k]==y[k] for k in ('input','ec','dg','ca3','context','mesh')) for x,y in zip(s,t))
   for d in q['distributions']:
    assert d['vocab_size']==50257 and d['input']==d['transmissions'][-1]['post_sha'];assert any(z['position']==d['pos'] and z['prefix']==d['prefix'] and z['mixed_sha']==d['transmissions'][-1]['pre_sha'] for z in q['lane_physical'])
   if q['kind']=='negative':assert q['lease_owner'] is None and not q['provenance']['all_positions_supported'] and all(not e['head'] for d in q['distributions'] for e in d['evidence'])
   elif q['kind']=='known':assert q['lease_owner']==q['expected_owner']

def test_real_pulse_and_receiver_gain(archive):
 for row in groups(archive).values():
  for (pulse,mode),q in row.items():
   z,p,d,e,r=first(q);assert p['tick']==d['before'] and r['tick']==e['tick'];assert abs(z['scalar_ach']-p['actual_ach'])<1e-8
   if pulse=='ach_low':assert p['actual_ach']==.125 and .12<r['ach']<.18
   if pulse=='ach_high':assert p['actual_ach']==.875 and .82<r['ach']<.90
   for z in q['lane_physical']:
    if mode=='none':assert z['measured_gain']==0 and not z['active']
    elif mode=='fixed':assert z['measured_gain']==.36
    else:assert abs(z['measured_gain']-.5*z['actual_ach'])<1e-12
   if mode!='none' and z['active']:
    assert any(o['cue_sha']==z['cue_sha'] for o in q['lane_observations'])

def test_same_role_reference_and_inactive_exact(archive):
 for row in groups(archive).values():
  for pulse in ('natural','ach_low','ach_high'):
   a,b,c=(row[pulse,m] for m in ('none','fixed','adaptive'));x,y,z=(first(q)[0] for q in (a,b,c))
   assert x['native_mix_sha']==y['native_mix_sha']==z['native_mix_sha'] and y['cue_sha']==z['cue_sha'] and x['actual_ach']==y['actual_ach']==z['actual_ach']
   if not y['active']:
    assert a['decoder']==b['decoder']==c['decoder'] and [d['full_logit_sha'] for d in a['distributions']]==[d['full_logit_sha'] for d in b['distributions']]==[d['full_logit_sha'] for d in c['distributions']]
  low=row['ach_low','adaptive'];high=row['ach_high','adaptive'];a=first(low)[0];b=first(high)[0];assert a['cue_sha']==b['cue_sha'];assert a['measured_gain']==.0625 and b['measured_gain']==.4375

def test_exact_qualified_stable_state_replay(archive):
 r=archive
 if r['event_mode']:
  old=json.loads((ROOT.parent/'overnight-wave21-role-lane'/'history_lane_180_none_public.json').read_text())['result'];checks=[q for q in old['before'] if q['source_mode']=='off'];by={(q['source'],tuple(z['text'] for z in q['history']),q['context_kind']):q for q in checks}
  for q in r['queries']:
   if q['pulse']=='natural' and q['source_mode']=='none':
    p=by[(q['source'],tuple(z['text'] for z in q['history']),q['context_kind'])];assert q['decoder']==p['decoder'] and [d['full_logit_sha'] for d in q['distributions']]==[d['full_logit_sha'] for d in p['distributions']]
 else:
  old=json.loads((ROOT.parent/'overnight-wave22-plasticity-localization'/f'drift_{r["seed"]}_both_freeze.json').read_text())['result'];assert r['stable_state']==old['post_state'];assert r['training']['projector_after']==old['training']['projector_after']==r['stable_state']['W']

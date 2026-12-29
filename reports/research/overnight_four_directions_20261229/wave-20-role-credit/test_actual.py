"""Actual archived matched role credit checks and bounded projection control."""
import collections,json,math
from pathlib import Path
import pytest,torch
from span_credit import span_direction
ROOT=Path(__file__).parent

@pytest.mark.parametrize('alpha',[.25,.75,1.])
def test_protected_direction_bound(alpha):
 x=torch.tensor([1.,1.,.5,0.]);p=torch.tensor([1.,0.,0.,0.]);y,info=span_direction(x,[p],alpha=alpha,restore_current=True,cap=2.5,trust=True)
 assert info['applied'] and 0<=info['alpha']<=alpha and info['scale']<=2.5 and torch.isfinite(y).all();assert info['self_ratio']<=1.00001
 assert abs(float(p@y))<=abs(float(p@x))+1e-6

def test_singular_observed_anchor():
 x=torch.tensor([1.,1.,1.]);p=x.clone();y,info=span_direction(x,[p,p],alpha=1.,restore_current=True,cap=2.5,trust=True)
 assert info['rank']==1 and info['scale']<=2.5 and info['self_ratio']<=1.00001 and torch.isfinite(y).all()

@pytest.fixture(scope='module',params=[(s,a) for s in (193,194) for a in ('native','frequency','protected')])
def native(request):
 s,a=request.param;d=json.loads((ROOT/f'credit_{s}_{a}.json').read_text());assert d['source']=='4aa429014f4a06ddc96b5140081389e98d477b6b';r=d['result'];assert r['seed']==s and r['arm']==a;return r

def test_exact_baseline_receipt(native):
 s=native['seed'];r=json.loads((ROOT.parent/'overnight-wave19-role-witness'/f'role_{s}_recovery.json').read_text())['result'];prior=[q for q in r['queries'] if q['mode']=='frame_recovery_1'];assert len(prior)==len(native['before'])==11
 for a,b in zip(prior,native['before']):
  assert a['source']==b['source'] and a['decoder']==b['decoder'] and [d['full_logit_sha'] for d in a['distributions']]==[d['full_logit_sha'] for d in b['distributions']]

def test_actual_training_writes_and_eligibility(native):
 t=native['training'];u=t['updates'];ls=t['lessons'];assert len(ls)==8 and sum(x['sll'] for x in ls)==len(u)==native['sll']-native['base']['sll']
 assert all(x['module_updates'].get('hippocampus',0)==0 for x in ls);assert all(x['actual_update_norm']>=0 and x['change']>=0 for x in u)
 assert len(t['prior_anchor_reads'])==6
 if u:assert t['projector_before']!=t['projector_after']
 for x in u:
  assert x['factor'] in (0.5,1.0) and len(x['anchor_margins'])==6
  if native['arm']=='native':assert x['factor']==1 and x['direction_sha']==x['read_sha']
  if native['arm']=='protected' and x['projection'].get('applied'):
   assert x['projection']['scale']<=2.5 and x['projection']['self_ratio']<=1.00001

def test_actual_motor_negative_scope(native):
 for stage in ('before','after'):
  qs=native[stage];assert len(qs)==11
  for q in qs:
   assert all(d['vocab_size']==50257 and d['input']==d['transmissions'][-1]['post_sha'] for d in q['distributions'])
   if q['kind']=='negative':assert q['lease_owner'] is None and not q['provenance']['all_positions_supported'] and all(not e['head'] for d in q['distributions'] for e in d['evidence'])
   elif q['kind']=='known':assert q['lease_owner']==q['expected_owner']

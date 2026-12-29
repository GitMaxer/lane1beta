import json,glob,math,pytest
from summarize import summarize
FILES=sorted(glob.glob('position_*.json'))
@pytest.fixture(params=FILES)
def a(request):return json.load(open(request.param))['result']
def test_native_writer(a):
 t=a['training'];n=sum(x['sll'] for x in t['lessons'])
 assert n==len(t['updates'])==len(t['encoder_directions'])==len(t['encoder_applied'])
 assert a['pre_state']['owners_sha']==a['post_state']['owners_sha']
 assert t['projector_before']!=t['projector_after']
 for d,p,u in zip(t['encoder_directions'],t['encoder_applied'],t['updates']):
  assert d['tick']==p['tick']==u['clock'];assert d['target']==u['target'];assert d['onset']==(u['pos']==0)
  expect={'onset_only':u['pos']==0,'continuation_only':u['pos']==1,'eos_only':u['pos']==2,'content_only':u['pos']!=2}[a['mode']]
  assert d['admitted']==expect
  if not expect:assert d['direction_norm']==0 and p['actual_delta_norm']==0 and p['before_sha']==p['after_sha']
  else:
   assert d['direction_norm']==d['raw_norm'] and p['actual_delta_norm']>0 and p['before_sha']!=p['after_sha']
 assert summarize(a)['admitted_requests']==summarize(a)['native_actual_nonzero']
def test_actual_query_evidence(a):
 for phase in ('before','after'):
  for x,y in zip(a[phase][::2],a[phase][1::2]):
   assert x['source_mode']=='off' and y['source_mode']=='factor'
   assert x['source']==y['source'] and x['expected_owner']==y['expected_owner']
   assert x['prep_stats'][0]['query']==y['prep_stats'][0]['query']
   for r in (x,y):
    if r['kind']=='known':assert r['lease_owner']==r['expected_owner']
    if r['kind']=='negative':
     assert r['lease_owner'] is None
     assert all(not q['qualified'] and q['positive_current_head']==0 for q in r['provenance']['positions'])
    assert all(q['vocab_size']==50257 and len(q['full_logit_sha'])==64 for q in r['distributions'])
    assert r['byte_complete']==(r['expected_bytes_hex'] is not None and r['produced_bytes_hex']==r['expected_bytes_hex'] and r['observed_eos'])
@pytest.mark.parametrize('seed',[192,193,194])
def test_shared_initial_state(seed):
 files=sorted(glob.glob(f'position_{seed}_*.json'));assert len(files)==4
 x,y,*rest=[json.load(open(f))['result'] for f in files]
 for a in [y]+rest:
  assert x['base']==a['base'] and x['owners']==a['owners'] and x['pre_state']==a['pre_state']
  assert x['anchor']['basis_sha']==a['anchor']['basis_sha']

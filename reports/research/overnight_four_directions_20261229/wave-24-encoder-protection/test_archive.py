import json,glob,math,pytest
from summarize import summarize
FILES=sorted(glob.glob('encoder_*.json'))
@pytest.fixture(params=FILES)
def a(request):return json.load(open(request.param))['result']
def test_native_writer_and_actual_protection(a):
 t=a['training'];n=sum(x['sll'] for x in t['lessons'])
 assert n==len(t['updates'])==len(t['encoder_directions'])==len(t['encoder_applied'])
 assert 0<a['anchor']['rank']<=a['anchor']['nonzero_rows']<=24;assert len(a['anchor']['singular_values'])==a['anchor']['rank']
 assert a['pre_state']['owners_sha']==a['post_state']['owners_sha']
 assert t['projector_before']!=t['projector_after']
 for d,p in zip(t['encoder_directions'],t['encoder_applied']):
  assert d['tick']==p['tick'];assert d['direction_norm']<=d['raw_norm']*a.get('cap',1.)+1e-7
  assert p['actual_delta_norm']>=0.
  if a['mode']=='projection':assert d['protected_anchor_overlap']<1e-6
 if a['mode']=='projection':assert a['anchor_drift']['old_population_map_relative']<1e-5
def test_native_owner_head_and_full_vocab(a):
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
def test_equal_cap_pair():
 assert len(FILES)==9
 for seed in (192,193,194):
  p,c=[json.load(open(f'encoder_{seed}_{m}_cap0p1.json'))['result'] for m in ('projection','norm_control')]
  assert p['base']==c['base'] and p['owners']==c['owners']
  assert p['anchor']['basis_sha']==c['anchor']['basis_sha']
  assert p['pre_state']==c['pre_state']
  assert summarize(p)['after']==summarize(c)['after']
  assert summarize(p)['old_lexical']==summarize(c)['old_lexical']

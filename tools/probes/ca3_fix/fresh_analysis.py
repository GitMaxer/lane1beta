"""Audit fixed independent native owner pairs; no arm selection or B gate bypass."""
import sys,json,statistics
from pathlib import Path
root=Path(sys.argv[1])
def read(p):return [json.loads(l)for l in p.read_text().splitlines()]
def index(rs):return {(x['label'],x['case']):x['row']for x in rs if x['stage']=='free'}
def mean(v):return statistics.mean(v)if v else None
out={}
for seed in (1881,1883):
 runs={}
 for arm in ('control','same-read-comp'):
  stem=root/f'seed{seed}-fresh-{arm}'
  r,c,p=[read(Path(str(stem)+f'-{kind}.jsonl'))for kind in ('native','credit','projector')]
  final=next(x for x in r if x['stage']=='summary');assert final['status']=='complete'
  assert 'exit 0' in Path(str(stem)+'.guard').read_text()
  assert r[0]['seed']==seed
  endpoints={};ix=index(r)
  initial={x['case_id'] for x in ix.values() if x['family']=='B' and x['exact_eos']}
  before_b={x['case_id'] for (label,k),x in ix.items() if label=='after_A360' and x['family']=='B' and x['exact_eos']}
  for label in ('initial','after_A360','after_B120','after_B240','after_B360'):
   rows=[v for (k,_),v in ix.items() if k==label]
   if not rows:continue
   assert len(rows)==16 and any(x['stage']=='restore' and x['label']==label and x['exact'] for x in r)
   stats={}
   for family in ('A','B'):
    v=[x for x in rows if x['family']==family]; available=[x for x in v if x['full_rank'] and x['full_rank'][0]['eventful']]
    exact=[x for x in v if x['exact_eos']]
    stats[family]={'exact':len(exact),'heldout_exact':sum(x['split']=='heldout'for x in exact),'available':len(available),'silent':len(v)-len(available),'available_wrong':len(available)-len(exact),'first_token_histogram':{str(t):sum(x['decision_ids'][0]==t for x in available if x['decision_ids'])for t in sorted({x['decision_ids'][0]for x in available if x['decision_ids']})},'exact_cases':[x['case_id']for x in exact],'new_vs_preB_exact':[x['case_id']for x in exact if family=='B' and x['case_id']not in before_b],'new_vs_preB_heldout':[x['case_id']for x in exact if family=='B' and x['case_id']not in before_b and x['split']=='heldout']}
   endpoints[label]=stats|{'n':len(rows),'ticks':sum(x['physical_ticks']for x in rows),'immediate_EOS':sum(x['immediate_eos']for x in rows),'restore':True,'rows':[{'case':x['case_id'],'first_available':bool(x['full_rank']and x['full_rank'][0]['eventful']),'decisions':x['decision_ids'],'exact':x['exact_eos'],'first_rank':x['full_rank'][0].get('rank')if x['full_rank']else None,'first_margin':x['full_rank'][0].get('margin')if x['full_rank']else None}for x in rows]}
  waves={}
  for x in r:
   if x['stage']!='train':continue
   i=x['wave'];rr=[v for v in c if v['wave']==i];z={'ticks':x['ticks'],'actual_updated':sum(y['updated']for y in x['credits'])}
   if i>=4:
    pp=[v for v in p if v['wave']==i and v['stage']=='B_projector'];cc=[v for v in rr if v['actual_updated']]
    assert len(cc)==len(pp)
    end=next(v for v in p if v['wave']==i and v['stage']=='B_end');assert end['representation_exact']
    for a,b in zip(cc,pp):
     assert a['native_eventful'] and a['receipt_bound'] and a['prior']['frozen_read_calc_max_abs_error']==0
     assert abs(a['full_read_norm']-b['original_norm'])<1e-6 and a['actual_W_delta']==b['applied']
     want=min(4,max(1,(b['original_norm']/b['residual_norm'])**2))if arm=='same-read-comp' and a['kind']=='content' and b['residual_norm']>0 else 1
     assert abs(a['content_gain_factor']-want)<1e-6
     assert not a['W_skip_redundant_STOP'] or (a['kind']=='EOS' and a['prior']['argmax_id']==50256 and a['actual_W_delta']==0)
    z.update(protected_drift=end['protected_score_l2'],representation_exact=True,skipped_W_STOP=sum(v['W_skip_redundant_STOP']for v in rr))
   for kind in ('content','EOS'):
    g=[v for v in rr if v['kind']==kind and v['prior']is not None];post=[v for v in g if v['detached_post_same_read'] is not None]
    z[kind]={'scored':len(g),'prior_rank1':sum(v['prior']['target_rank']==1 for v in g),'prior_margin_mean':mean([v['prior']['target_margin']for v in g]),'post_rank1':sum(v['detached_post_same_read']['target_rank']==1 for v in post),'post_n':len(post),'gain_mean':mean([v['content_gain_factor']for v in g]),'W_delta_sum':sum(v['actual_W_delta']or 0 for v in g)}
   if i>=4:
    z['by_content_target']={}
    for target in sorted({v['target']for v in rr if v['kind']=='content'}):
     g=[v for v in rr if v['target']==target and v['prior']is not None];post=[v for v in g if v['detached_post_same_read'] is not None]
     z['by_content_target'][str(target)]={'scored':len(g),'prior_margin_mean':mean([v['prior']['target_margin']for v in g]),'prior_rank1':sum(v['prior']['target_rank']==1 for v in g),'post_rank1':sum(v['detached_post_same_read']['target_rank']==1 for v in post),'gain_mean':mean([v['content_gain_factor']for v in g]),'W_delta_sum':sum(v['actual_W_delta']or 0 for v in g)}
   waves[str(i)]=z
  runs[arm]={'summary':final,'endpoints':endpoints,'waves':waves,'n_free':sum(e['n']for e in endpoints.values()),'eval_ticks':sum(e['ticks']for e in endpoints.values()),'training_ticks':sum(w['ticks']for w in waves.values()),'updates':sum(w['actual_updated']for w in waves.values())}
  if arm=='control':base=ix;bt={x['wave']:x for x in r if x['stage']=='train'}
  else:
   pre=[k for k in ix if k[0]in ('initial','after_A360')]
   assert len(pre)==32 and all(base[k]==ix[k]for k in pre)
   # Cross-owner digest differs despite matching observed fields; do not infer why or claim digest equality.
   train_matches={}
   for x in r:
    if x['stage']!='train' or x['wave']>3:continue
    y=bt[x['wave']]
    a={k:v for k,v in x.items()if k not in ('before','after')};b={k:v for k,v in y.items()if k not in ('before','after')}
    assert a==b
    for where in ('before','after'):
     assert {k:v for k,v in x[where].items()if k!='digest'}=={k:v for k,v in y[where].items()if k!='digest'}
    train_matches[str(x['wave'])]={'all_train_receipts_and_owner_fields_except_digest':True,'exact_full_owner_digest_before':x['before']['digest']==y['before']['digest'],'exact_full_owner_digest_after':x['after']['digest']==y['after']['digest']}
   runs['matched_preB_training_fields']=train_matches
   assert runs['control']['summary']['A_gate']==final['A_gate']
   runs['matched_preB_raw_exact']=32
   runs['matched_preB_training_exact']=3
 out[str(seed)]=runs
print(json.dumps(out,indent=2,allow_nan=False))

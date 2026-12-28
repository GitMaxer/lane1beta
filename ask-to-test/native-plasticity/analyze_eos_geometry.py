"""Recompute geometry-stage results; partial logs never counted as completed."""
import gzip,json,statistics
from pathlib import Path
ROOT=Path(__file__).parent
out={}
for p in sorted(ROOT.glob('eos-geometry-seed*.jsonl.gz')):
 seed=p.name.split('seed')[1].split('.')[0]
 def read(path):
  with gzip.open(path,'rt') as f:return {x['stage']:x for x in map(json.loads,f)}
 stages=read(p);prior=read(ROOT/f'eos-causal-seed{seed}.jsonl.gz')
 actual=stages.get('after_native_B',{});features={r['case_id']:r['full_rank'][0]['feature_sha256'] for r in actual.get('rows',[])};res={}
 for st in ('after_A','after_native_B','post_B_new_direction_old_norm','post_B_old_direction_new_norm'):
  if st not in stages:continue
  rows=stages[st]['rows'];res[st]={}
  if st.startswith('post_B_'):
   assert stages[st]['exact_restore'] and stages[st]['components']['nonW_sha']==actual['components']['nonW_sha']
   assert all(r['full_rank'][0]['feature_sha256']==features[r['case_id']] for r in rows)
  for fam in 'AB':
   rr=[r for r in rows if r['family']==fam]
   assert all(r['full_rank'][0]['full_vocabulary_count']==50257 for r in rr)
   res[st][fam]={'n':len(rr),'exact':sum(r['decision_ids']==[r['target'],50256] for r in rr),'initial_correct':sum(r['decision_ids'][:1]==[r['target']] for r in rr),'immediate_eos':sum(r['decision_ids']==[50256] for r in rr),'repeat_target_to_budget':sum(r['decision_ids']==[r['target']]*3 and r['finish_reason']=='token_budget' for r in rr),'median_first_margin':statistics.median(r['full_rank'][0]['margin'] for r in rr),'decisions':{r['case_id']:r['decision_ids'] for r in rr}}
 matches={k:stages['native_B_train']['after'][k]==prior['native_B_train']['after'][k] for k in prior['native_B_train']['after']} if 'native_B_train' in stages else {}
 out[seed]={'status':stages.get('summary',{}).get('status','partial'),'post_native_W_restored':stages.get('summary',{}).get('post_native_W_restored',False),'geometry':stages.get('EOS_geometry'),'prior_post_B_component_equal':matches,'results':res}
print(json.dumps(out,indent=2,sort_keys=True))

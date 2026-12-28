"""Recompute full-vocabulary EOS intervention counts from compressed native receipts."""
import gzip,json,statistics
from pathlib import Path
ROOT=Path(__file__).parent
out={}
for seed in (71,101):
 def read(name):
  with gzip.open(ROOT/name,'rt') as f:return {x['stage']:x for x in map(json.loads,f)}
 stages=read(f'eos-causal-seed{seed}.jsonl.gz');prior=read(f'full-seed{seed}.jsonl.gz')
 a={r['case_id'] for r in stages['after_A']['rows'] if r['family']=='A' and r['decision_ids']==[r['target'],50256]}
 results={}
 for stage in ('after_A','after_native_B','post_B_old_A_W_diagnostic','post_B_old_EOS_only','post_B_post_EOS_old_other'):
  if stage not in stages:continue
  rows=stages[stage]['rows'];results[stage]={}
  for family in ('A','B'):
   rr=[r for r in rows if r['family']==family]
   if not rr:continue
   exact={r['case_id'] for r in rr if r['decision_ids']==[r['target'],50256]}
   assert all(r['full_rank'][0]['full_vocabulary_count']==50257 for r in rr)
   results[stage][family]={'n':len(rr),'exact':len(exact),'acquired_retained':len(exact&a),'first_correct':sum(r['decision_ids'][:1]==[r['target']] for r in rr),'immediate_eos':sum(r['decision_ids']==[50256] for r in rr),'median_first_margin':statistics.median(r['full_rank'][0]['margin'] for r in rr),'median_first_rank':statistics.median(r['full_rank'][0]['rank'] for r in rr)}
 before=stages['native_B_train']['before'];after=stages['native_B_train']['after']
 matches={k:after[k]==prior['native_B_train']['after'][k] for k in after}
 actual=stages['after_native_B']['components']
 for st in results:
  if st.startswith('post_B_'):
   assert stages[st]['exact_restore'] and stages[st]['components']['nonW_sha']==actual['nonW_sha']
 first={r['case_id']:r['full_rank'][0]['feature_sha256'] for r in stages['after_native_B']['rows']}
 feature_matches={st:sum(r['full_rank'][0]['feature_sha256']==first[r['case_id']] for r in stages[st]['rows']) for st in results if st.startswith('post_B_')}
 out[str(seed)]={'status':stages.get('summary',{}).get('status','partial'),'prior_pre_B_components_equal':before==prior['native_B_train']['before'],'prior_post_B_component_equal':matches,'first_feature_hash_matches':feature_matches,'column_deltas':stages.get('column_deltas'),'results':results,'reported_terminal':stages.get('summary')}
print(json.dumps(out,indent=2,sort_keys=True))

"""Recompute native matched replay selection, feature differences, full-rank/free outcomes."""
import gzip,json
from pathlib import Path
d=[json.loads(l)for l in gzip.open(Path(__file__).parent/'seed137.jsonl.gz','rt')]
assert d[-1]['status']=='completed'
start=next(x for x in d if x['stage']=='start')
store=next(x for x in d if x['stage']=='actual_A_store')
base=next(x for x in d if x['stage']=='after_A_fit')
acquired={r['case_id']for r in base['rows']if r['family']=='A' and r['exact_eos']}
ar={}
def study(rows):
 return {f:{'n':sum(r['family']==f for r in rows),'exact':sum(r['family']==f and r['exact_eos']for r in rows),
 'first_correct':sum(r['family']==f and r['first_correct']for r in rows),
 'immediate_eos':sum(r['family']==f and bool(r['decision_ids']and r['decision_ids'][0]==50256)for r in rows),
 'actual_eval_ticks':sum(r['physical_ticks']for r in rows if r['family']==f)}for f in ('A','B')}
for arm in ('read-only','write'):
 windows=[r for r in d if r['stage']=='isolated_native_SWR'and r['arm']==arm]
 b=next(r for r in d if r['stage']=='actual_B_train'and r['arm']==arm)
 assert len(windows)==3
 for r in windows:
  assert r['before']['W_sha']==r['after']['W_sha'] and r['before']['ep_bank_sha']==r['after']['ep_bank_sha'] and r['before']['clock']==r['after']['clock']
  if arm=='read-only':assert r['before']['swr_apical_sha']==r['after']['swr_apical_sha']
  else:assert r['before']['swr_apical_sha']!=r['after']['swr_apical_sha']
 ar[arm]={'pre_owner':windows[0]['before'],'indices':[r['indices']for r in windows],'rng_after':[r['after']['hippo_rng_sha']for r in windows],
 'actual_apical_updates':windows[-1]['writer_stats']['apical_replay_updates'],'episode_replays':sum(len(r['indices'])for r in windows),
 'post_swr':windows[-1]['after'],'B_train_ticks':b['actual_ticks'],'B_actual_credits':b['train_receipt']['spiking_token_updates'],
 'B_native_W_motion':b['train_receipt']['spiking_readout_applied_delta_norm_sum'],'B_actual_resident_episodes':b['train_receipt']['hippocampal_episodes_trained']}
 for phase in ('after_SWR','after_B'):
  r=next(x for x in d if x['stage']==arm+'_'+phase);assert r['exact_restore']
  ar[arm][phase]=study(r['rows'])|{'acquired_A_retained':sum(r['case_id']in acquired and r['exact_eos']for r in r['rows'])}
assert ar['read-only']['pre_owner']==ar['write']['pre_owner'] and ar['read-only']['indices']==ar['write']['indices'] and ar['read-only']['rng_after']==ar['write']['rng_after']
compare={}
for phase in ('after_SWR','after_B'):
 rows=[next(r['rows']for r in d if r['stage']==a+'_'+phase)for a in ('read-only','write')]
 rr=[]
 for x,y in zip(*rows):
  assert x['case_id']==y['case_id']
  a,b=x['full_rank'][0],y['full_rank'][0]
  rr.append({'case':x['case_id'],'family':x['family'],'decision_equal':x['decision_ids']==y['decision_ids'],
       'first_feature_equal':a['feature_sha256']==b['feature_sha256'],'first_rank_sham':a['rank'],'first_rank_write':b['rank'],
       'first_margin_sham':a['margin'],'first_margin_write':b['margin'],'first_margin_delta':b['margin']-a['margin'] if a['margin'] is not None and b['margin']is not None else None})
 compare[phase]={'decision_equal':sum(r['decision_equal']for r in rr),'first_feature_equal':sum(r['first_feature_equal']for r in rr),'cases':rr}
print(json.dumps({'source_sha':start['source_commit'],'seed':start['seed'],'A_native_store_ticks':store['actual_ticks'],'A_actual_stores':store['train_receipt']['hippocampal_episodes_trained'],'base':study(base['rows']),'acquired_A':sorted(acquired),'arms':ar,'comparisons':compare},indent=2))

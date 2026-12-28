"""Recompute actual sleep/idle matched owner, phases, acquired identities, margins."""
import gzip,json,statistics,collections
from pathlib import Path
p=Path(__file__).parent
out={};baseline=None
for mode in ('sleep','idle'):
 r=[json.loads(l)for l in gzip.open(p/f'seed137-{mode}.jsonl.gz','rt')]
 assert r[-1]['status']=='completed'
 start=next(x for x in r if x['stage']=='start');b=next(x for x in r if x['stage']=='baseline_A')
 end=next(x for x in r if x['stage']=='physical_end');a=next(x for x in r if x['stage']=='after_physical_awake')
 assert start['actual_native_owner']['full_sha']==start['reference_full_sha'] and b['exact_restore'] and a['exact_restore']
 assert end['actual_ticks']==3000 and end['awake'] and end['after']['clock']-end['before']['clock']==3000
 assert end['after']['cortex_clock']-end['before']['cortex_clock']==3000
 if baseline is None:baseline=b
 else:assert baseline==b
 acquired={x['case_id']for x in b['actual_rows']if x['exact_eos']}
 ar={x['case_id']:x for x in a['actual_rows']}
 cases=[]
 for x in b['actual_rows']:
  y=ar[x['case_id']];u=x['full_rank'][0];v=y['full_rank'][0]
  cases.append({'case':x['case_id'],'baseline_margin':u['margin'],'final_margin':v['margin'],'margin_delta':v['margin']-u['margin'],
      'first_feature_equal':u['feature_sha256']==v['feature_sha256'],'native_exact_retained':y['exact_eos'],'native_final_decision_ids':y['decision_ids']})
 chunks=[x for x in r if x['stage']=='physical_chunk'];assert chunks[-1]['actual_ticks']==3000
 assert all(a['actual_ticks']<b['actual_ticks'] for a,b in zip(chunks,chunks[1:]))
 phase=[];previous='awake'
 phase_counts=collections.Counter()
 for e in end['phase_events']:
  if e['event']=='transition':phase.append(e)
 for i,c in enumerate(chunks):
  phase_counts[c['phase']]+=c['actual_ticks']-(chunks[i-1]['actual_ticks']if i else 0)
 last=chunks[-1]
 out[mode]={'native_owner':start['actual_native_owner'],'actual_physical_ticks':end['actual_ticks'],'phase_events':phase,
  'final_awake':end['awake'],'native_last_state':{k:last[k]for k in ('actual_ATP','actual_ACh','actual_ado','actual_pressure','replay_events','replay_synapses')},
  'actual_swr_gate':last.get('swr_gate',{}),'sleep_report':end['sleep_report'],
  'changed_components':{k:end['before'][k]!=end['after'][k] for k in end['before']if k.endswith('_sha')},
  'actual_A_retained':sum(ar[x]['exact_eos']for x in acquired),'actual_B_exact':sum(x['family']=='B'and x['exact_eos']for x in a['actual_rows']),
  'actual_A_baseline_mean_margin':statistics.mean(x['baseline_margin']for x in cases),
  'actual_A_final_mean_margin':statistics.mean(x['final_margin']for x in cases),
  'actual_A_feature_exact':sum(x['first_feature_equal']for x in cases),'cases':cases,
  'actual_eval_ticks':sum(x['physical_ticks']for x in b['actual_rows']+a['actual_rows'])}
print(json.dumps(out,indent=2))

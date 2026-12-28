"""Recompute numeric draw equality, uniform->Bernoulli decisions and selected native owners."""
import gzip,json
from pathlib import Path
p=Path(__file__).parent
def flat(x):
 if isinstance(x,list):
  for y in x:yield from flat(y)
 else:yield x
def compare_shape(a,b):return list(flat(a))==list(flat(b))
out={}
for f in sorted(p.glob('tape*.jsonl.gz')):
 data=[json.loads(l)for l in gzip.open(f,'rt')]
 assert data[-1]['status']=='completed'
 seed=data[0]['seed'];rows=[r for r in data if r['stage']=='cpu_cpu_gate'];assert len(rows)==4
 controls={r['case']:r for r in data if r['stage']=='stock_vs_stable'}
 cases={k:{'stock_margin':x['stock']['full_rank'][0]['margin'],'stable_margin':x['stable']['full_rank'][0]['margin'],'stock_stable_decision_equal':x['same_stock_stable_decision'],'stock_stable_full_rank_equal':x['stock']['full_rank']==x['stable']['full_rank'],'screen_owner_exact':x['exact_screen_owner'],'screen_feature_exact':x['exact_screen_first_feature'],'tapes':{}}for k,x in controls.items()}
 for r in rows:
  assert r['replay_exact'] and r['exact_state_restore'] and all(x['same_native_draw'] and compare_shape(x['value'],x['native_draw']) for x in r['draws'])
  count={k:0 for k in ('basal_bernoulli','basal_uniform','ou_standard_normal')};events={}
  for x in r['draws']:
   kind=x['key'][2];count[kind]+=len(list(flat(x['value'])))
   if kind=='basal_bernoulli':events[(x['key'][0],x['key'][1],x['key'][3])]=list(flat(x['value']))
   elif kind=='basal_uniform':events[(x['key'][0],x['key'][1],x['key'][3])]=[int(u<p)for u,p in zip(flat(x['value']),flat(x['argument']))]
  cases[r['case']]['tapes'][r['kind']]={'draw_calls':len(r['draws']),'actual_neuron_steps':len(r['phys']),'scalar_counts':count,'same_actual_draws':sum(x['same_native_draw']for x in r['draws']),
      'stable_native_exact':r['native_uninstrumented_exact'],'replay_exact':r['replay_exact'],'nearest_raw_voltage_threshold':min(x['nearest_threshold_abs']for x in r['phys']),
      'actual_physical_ticks':r['result']['physical_ticks'],'native_winner':r['result']['decision_ids'],'actual_margin':r['result']['full_rank'][0]['margin'],
      'event_keys':sorted([(k,v)for k,v in events.items()])}
 for k,c in cases.items():
  b=c['tapes']['realized'].pop('event_keys');u=c['tapes']['uniform'].pop('event_keys')
  assert [k for k,v in b]==[k for k,v in u]
  c['same_realized_U_lt_p_elements']=sum(x==y for (_,v),(_,z) in zip(b,u)for x,y in zip(v,z))
  c['total_elements']=sum(len(v)for k,v in b)
  c['realized_uniform_exact_events']=b==u
 out[str(seed)]=cases
print(json.dumps(out,indent=2))

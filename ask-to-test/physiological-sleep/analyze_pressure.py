"""Recompute native chemistry access factorial and clock/event counts."""
import collections,gzip,json,statistics
from pathlib import Path
p=Path(__file__).parent
rows=[json.loads(l)for l in gzip.open(p/'seed137-pressure-factorial.jsonl.gz','rt')]
assert rows[-1]['status']=='completed' and rows[-1]['exact_baseline_restore']
out={}
for c in [r for r in rows if r['stage']=='condition']:
 arm=c['arm'];assert c['fixed_components_exact']
 rs=[r for r in rows if r['stage']=='actual_case'and r['arm']==arm]
 assert len(rs)==6 and all(r['exact_owner_restore'] for r in rs)
 ticks=[x for r in rs for x in r['actual_ticks']]
 assert len(ticks)==sum(r['result']['physical_ticks']for r in rs)
 for r in rs:
  t=[x['tick']for x in r['actual_ticks']]
  assert t==list(range(t[0],t[0]+len(t)))
 eventful=[r['result']['full_rank'][0]for r in rs if r['result']['full_rank'][0]['eventful']]
 out[arm]={'condition':c,'actual_cases':len(rs),'exact_A':sum(r['result']['exact_eos']for r in rs),
    'first_eventful':len(eventful),'no_token':sum(not r['result']['decision_ids']for r in rs),
    'first_target_margin_mean':statistics.mean(r['margin']for r in eventful)if eventful else None,
    'phase_counts':dict(collections.Counter(x['phase_after']for x in ticks)),'actual_physical_ticks':len(ticks),
    'actual_combined_spikes':sum(x['spikes']for x in ticks),'actual_zone_ado_range':[min(x['zone_ado_mean']for x in ticks),max(x['zone_ado_mean']for x in ticks)],
    'actual_min_ATP':min(x['min_ATP']for x in ticks),'actual_first_windows':sum(len(r['result']['full_rank'][0]['observed_windows'])for r in rs),
    'actual_first_eventful_windows':sum(w['final_zonal_event']for r in rs for w in r['result']['full_rank'][0]['observed_windows'])}
print(json.dumps({'source':rows[0],'arms':out,'actual_physical_ticks':sum(r['actual_physical_ticks']for r in out.values())},indent=2))

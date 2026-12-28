"""Recompute pressure recovery summary from native JSONL (.gz accepted), not a simulator."""
import argparse,gzip,json,statistics
from pathlib import Path
def read(p):
 with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return [json.loads(l)for l in f]
def one(p):
 rs=read(p);get=lambda k:next(r for r in rs if r['stage']==k)
 start=get('start');end=get('physical_end');cond=get('conditioned_acquisition');summary=get('summary')
 chunks=[r for r in rs if r['stage']=='physical_chunk'];assert chunks[-1]['actual_ticks']==end['actual_ticks']
 assert end['after']['clock']-end['before']['clock']==end['actual_ticks']
 assert end['after']['cortex_clock']-end['before']['cortex_clock']==end['actual_ticks']
 cycles={}
 for r in chunks:
  s=r['actual_swr_stats']
  if s.get('sleep_cycle') and s.get('replayed'):
   cycles[s['sleep_cycle']]={'replayed':s['replayed'],'language_connected':s['swr_language_replay_connected'],'last_gate':r['swr_gate']}
 evaluations=[r for r in rs if r['stage']=='after_physical_awake']
 assert bool(evaluations)==bool(end['awake'])
 result={'mode':start['mode'],'source_commit':start['source_commit'],'common_owner':start['actual_native_owner']['full_sha'],
 'conditioned_owner':end['before']['full_sha'],'conditioned_A_exact':cond['conditioned_A_exact'],
 'status':summary['status'],'actual_ticks':end['actual_ticks'],'phase':end['phase'],'awake':end['awake'],
 'phase_events':end['phase_events'],'changed_components':{k:end['before'][k]!=end['after'][k] for k in end['before']},
 'sample_trajectory':[{'elapsed':r['actual_ticks'],'phase':r['phase'],'ATP_mean':statistics.mean(r['actual_ATP']),'pressure':r['actual_pressure']} for r in chunks if r['actual_ticks']%512==0 or r is chunks[-1]],
 'replay_cycles':{str(k):{'replayed':v['replayed'],'language_connected':v['language_connected'],'joint_gate_ticks':v['last_gate']['joint_gate_ticks']}for k,v in cycles.items()},
 'final_swr_cortical_write':end['sleep_report'].get('hippocampus_swr_cortical_write'), 'final_tagged_replay':end['sleep_report'].get('cortical_tagged_replay'),
 'final_summary':summary}
 return result
def main():
 p=argparse.ArgumentParser();p.add_argument('sleep',type=Path);p.add_argument('idle',type=Path);a=p.parse_args()
 sleep,idle=one(a.sleep),one(a.idle)
 assert sleep['source_commit']==idle['source_commit'] and sleep['common_owner']==idle['common_owner'] and sleep['conditioned_owner']==idle['conditioned_owner'] and sleep['conditioned_A_exact']==idle['conditioned_A_exact']==0
 assert sleep['actual_ticks']==idle['actual_ticks']
 print(json.dumps({'sleep':sleep,'idle':idle},indent=2))
if __name__=='__main__':main()

"""Audit long-horizon native candidate/stock comparison using fixed pulse dose and per-cell final ATP/rates."""
import argparse,collections,gzip,json,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('input',type=Path);a=p.parse_args()
with (gzip.open(a.input,'rt')if str(a.input).endswith('.gz')else open(a.input))as f:rs=[json.loads(l)for l in f]
groups={};out=[];ticks=0;cells=0
for r in rs:
 if r['stage']!='trial':continue
 k=(r['seed'],r['level']);b=r['block_ahp'];assert r['n']==24 and not r['external_energy'] and r['actual_input_dose']==r['actual_predeclared_pulse_dose'] and r['actual_drive_sha']==r['pulse_sha']
 groups.setdefault(k,{})[b]=r['pulse_sha']
 e=r['final_energy'][0];rates=[x/1000 for x in r['per_cell_tail1000_spikes']]
 assert len(e)==len(rates)==24 and sum(r['per_cell_total_spikes'])==sum(x['actual_spikes']for x in r['rows'])
 z={'seed':r['seed'],'level':r['level'],'AHP_attenuation':b,'checkpoints':[],'first_mean_window_ATP_below_.8':next((x['end_tick']for x in r['rows']if x['energy']<.8),None),
  'final_mean_ATP':statistics.mean(e),'final_min_ATP':min(e),'final_cells_ATP_ge_.8':sum(x>=.8 for x in e),'tail1000_cells_rate_and_final_ATP_criterion':sum(.024<=x<=.036 and y>=.8 for x,y in zip(rates,e))}
 for end in (3000,6000,9000,12000):
  t=[x for x in r['rows']if end-1000<x['end_tick']<=end];assert len(t)==10
  rate=statistics.mean(x['rate']for x in t);energy=statistics.mean(x['energy']for x in t)
  z['checkpoints'].append({'end_tick':end,'rate':rate,'ATP':energy,'Ca':statistics.mean(x['ca']for x in t),'target_band':.024<=rate<=.036,'target_and_ATP':.024<=rate<=.036 and energy>=.8})
 assert abs(statistics.mean(rates)-z['checkpoints'][-1]['rate'])<1e-12
 ticks+=r['actual_ticks'];cells+=r['actual_ticks']*24;out.append(z)
for k,v in groups.items():assert len(v)==2 and len(set(v.values()))==1
print(json.dumps({'actual_pool_steps':ticks,'cell_step_equivalent':cells,'matched_groups':len(groups),'trials':out},indent=2))

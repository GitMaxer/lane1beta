"""Audit matched realizations, actual tail rates/Ca/ATP and diagnostic target-energy criteria."""
import argparse,collections,gzip,json,statistics,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('input',type=Path);a=p.parse_args()
with (gzip.open(a.input,'rt')if str(a.input).endswith('.gz')else open(a.input))as f:rs=[json.loads(l)for l in f]
groups={};by_mode={};ticks=0;cells=0
for r in rs:
 if r['stage']!='trial':continue
 k=(r['seed'],r['n'],r['target'],r['level']);b=r['block_ahp'];assert not r['external_energy'] and r['form']=='pulse'
 assert r['actual_input_dose']==r['actual_predeclared_pulse_dose'] and r['actual_drive_sha']==r['pulse_sha']
 z={}
 for size in (5,10):
  tail=r['rows'][-size:];T=sum(x['ticks']for x in tail);assert T==100*size
  rate=sum(x['actual_spikes']for x in tail)/(T*r['n'])
  z[f'tail{T}']={'rate':rate,'target_band':.8*r['target']<=rate<=1.2*r['target'],
       **{x:statistics.mean(y[x]for y in tail)for x in ('ca','energy','ahp','margin','theta','theta_base','v_d')}}
  z[f'tail{T}']['target_and_energy']=z[f'tail{T}']['target_band']and z[f'tail{T}']['energy']>=.8
 z['final_energy']=statistics.mean(r['final_energy'][0]);groups.setdefault(k,{})[b]=(z,r['pulse_sha'])
 ticks+=r['actual_ticks'];cells+=r['actual_ticks']*r['n']
paired=[]
for k,arms in groups.items():
 assert len(arms)==6 and len(set(v[1]for v in arms.values()))==1
 stock=arms[0.][0]
 for b,(z,_)in arms.items():
  for tail in ('tail500','tail1000'):z[tail]['ca_vs_stock']=z[tail]['ca']/stock[tail]['ca'] if stock[tail]['ca']else None
  paired.append({'seed':k[0],'n':k[1],'target':k[2],'level':k[3],'attenuation':b,**z})
  by_mode.setdefault((k[1],k[2],k[3],b),[]).append(z)
agg={}
for k,vs in by_mode.items():
 agg['/'.join(map(str,k))]={tail:{q:statistics.mean(x[tail][q]for x in vs)for q in vs[0][tail]}for tail in ('tail500','tail1000')}
print(json.dumps({'actual_pool_steps':ticks,'actual_cell_step_equivalent':cells,'matched_groups':len(groups),'paired':paired,'aggregate':agg,'target_tail500':sum(x['tail500']['target_band']for x in paired),'target_tail1000':sum(x['tail1000']['target_band']for x in paired),'target_and_energy_tail500':sum(x['tail500']['target_and_energy']for x in paired),'target_and_energy_tail1000':sum(x['tail1000']['target_and_energy']for x in paired)},indent=2))

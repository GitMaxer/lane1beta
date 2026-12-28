"""Recompute actual tail rate and paired AHP×energy effects with fixed supplied AMPA dose."""
import argparse,collections,gzip,json,statistics,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('input',type=Path);a=p.parse_args()
with (gzip.open(a.input,'rt')if str(a.input).endswith('.gz')else open(a.input))as f:rs=[json.loads(l)for l in f]
groups={};by_mode={};max_dose_error=0.;ticks=0;cells=0
for r in rs:
 if r['stage']!='trial':continue
 k=(r['seed'],r['n'],r['target'],r['level'],r['form']);arm=(r['block_ahp'],r['external_energy'])
 err=max(abs(x-y)for x,y in zip(r['actual_input_dose'],r['actual_predeclared_pulse_dose']))
 max_dose_error=max(max_dose_error,err)
 assert all(math.isclose(x,y,rel_tol=1e-7,abs_tol=1e-6)for x,y in zip(r['actual_input_dose'],r['actual_predeclared_pulse_dose']))
 tail=r['rows'][-5:];n=t=sum(x['ticks']for x in tail);assert n==500
 z={'tail_rate':sum(x['actual_spikes']for x in tail)/(t*r['n']),'tail_spikes':sum(x['actual_spikes']for x in tail),
 'tail_raw_supra':sum(x['raw_supra']for x in tail),'tail_refractory_blocked':sum(x['refractory_blocked']for x in tail)}
 z.update({x:statistics.mean(y[x]for y in tail)for x in ('ca','energy','ahp','margin','theta','theta_base','v_d')})
 groups.setdefault(k,{})[arm]=(z,r['pulse_sha'])
 by_mode.setdefault((r['n'],r['target'],r['level'],r['form'],*arm),[]).append(z)
 ticks+=r['actual_ticks'];cells+=r['actual_ticks']*r['n']
paired=[]
for k,arms in groups.items():
 if len(arms)!=4:continue
 assert len(set(q[1]for q in arms.values()))==1
 a,b,c,d=[arms[i][0]['tail_rate']for i in ((False,False),(False,True),(True,False),(True,True))]
 paired.append({'seed':k[0],'n':k[1],'target':k[2],'level':k[3],'form':k[4],'rate00':a,'rate01':b,'rate10':c,'rate11':d,'AHP_effect_with_local_energy':c-a,'energy_effect_with_AHP':b-a,'energy_effect_without_AHP':d-c,'interaction':d-c-b+a})
aggregate={'/'.join(map(str,k)):{q:statistics.mean(x[q]for x in vs)for q in vs[0]}for k,vs in by_mode.items()}
print(json.dumps({'status':rs[-1]['stage'],'actual_pool_steps':ticks,'actual_cell_step_equivalent':cells,'max_equal_dose_error':max_dose_error,'paired':paired,'aggregate':aggregate},indent=2))

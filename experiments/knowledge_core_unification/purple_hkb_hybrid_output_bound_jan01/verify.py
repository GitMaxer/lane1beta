import json
from pathlib import Path

def verify():
 p=Path(__file__).parent;fs=sorted(p.glob('final_*.json'))+sorted(p.glob('exposed_*.json'));assert len(fs)==10
 new=old=local=stress=acq=prior=0
 for f in fs:
  assert f.stat().st_size<400000
  d=json.loads(f.read_text())
  if 'actual'not in d:
   assert d['source_mutations']==0 and 'bounded search'in d['stress']['reason'];stress+=1;continue
  outside=d['actual']['incidence']['outside'];base=d['actual']['incidence']['scope'];n=sum(base.values());assert n+sum(outside.values())==192
  for k,a in d['actual'].items():
   assert a['outside']==outside and sum(a['scope'].values())==n and set(a['scope'])<={'near_exact','refused'}
   r=d['arms'][k]['adapter'];assert d['arms'][k]['heap']<=4096
   if k.startswith(('hybrid','direct'))and r['accepted']:
    assert r['global_bound']<=1e-6 and r['attempts'][f"{r['selected'][0]}:{r['selected'][1]}"]['fit_max']<=d['eps'];assert a['scope']['refused']==0
    assert all(v['ok']for v in r['guard']['direct_guard_span'].values())
  h=d['actual']['hybrid_lp']['scope'];assert h==d['actual']['hybrid_pinv']['scope'];assert d['actual']['direct_lp']['scope']==d['actual']['direct_pinv']['scope']
  if h['near_exact']>base['near_exact']:
   new+=h['near_exact'];assert d['actual']['direct_lp']['scope']==h;assert d['arms']['hybrid_lp']['adapter']['direct_mask']==15
  elif h['near_exact']:
   old+=h['near_exact'];assert d['arms']['hybrid_lp']['adapter']['direct_mask']==0 and d['actual']['direct_lp']['scope']['near_exact']==0
  if d['acquisition']:acq+=d['acquisition']['receipts']
  if 'local_revoke'in d:
   r=d['local_revoke']['result'];assert r['old_stale']and r['exact_all']and r['actual']['scope']==h and r['actual']['outside']==outside;local+=1
  if 'prior_lifecycle'in d:
   assert all(v['all_categorical_exact']for v in d['prior_lifecycle']);assert sum(v['adapter_exact_preserved']for v in d['prior_lifecycle'])==1;prior+=len(d['prior_lifecycle'])
 assert (new,old,local,stress,acq,prior)==(130,22,6,2,240,2)
 print('10 transparent records: 130 new finite-output hypotheses +22 retained incidence; 6 actual guard lifecycle,2 prior conflict,240 acquired receipts; 2 bounded metadata challenges no acquisition')
if __name__=='__main__':verify()

import json,gzip,collections
from pathlib import Path
rootdir=Path(__file__).parent;results={}
for seed,name in [('2237','architecture-ach-type-wording-confirmation'),('2239','architecture-ach-type-wording-transport')]:
 a=list(map(json.loads,gzip.open(rootdir.parent/name/f'{seed}-color-main.jsonl.gz','rt')));b=list(map(json.loads,gzip.open(rootdir/f'{seed}-color-main.jsonl.gz','rt')))
 def rows(n,label):return {z['case']:z for z in n if z['stage']=='free'and z['label']==label}
 base=rows(b,'after_training');prior=rows(a,'after_training');f=rows(a,'cross_full');s=rows(b,'cross_sensory');assert len(base)==len(prior)==len(f)==len(s)==32 and all(base[k]['row']==prior[k]['row']for k in base)
 out=[]
 for k,z in s.items():
  p=z['preps'][0];v=base[k]['preps'][0];w=f[k]['preps'][0]
  if p['transport']['view']==1:
   out.append({'case':k,'same_stock_poles':p['poles']==v['poles'],'same_stock_chosen':p['chosen_sha']==v['chosen_sha'],'same_full_poles':p['poles']==w['poles'],'same_full_chosen':p['chosen_sha']==w['chosen_sha'],'same_stock_read':z['actual_first_read']['read']==base[k]['actual_first_read']['read'],'same_full_read':z['actual_first_read']['read']==f[k]['actual_first_read']['read'],'stock_exact':base[k]['row']['exact_eos'],'sensory_exact':z['row']['exact_eos'],'full_exact':f[k]['row']['exact_eos']})
 assert len(out)==16
 results[seed]={'changed':16,'metrics':{k:sum(z[k]for z in out)for k in out[0]if k!='case'},'rows':out}
print(json.dumps(results,indent=2))

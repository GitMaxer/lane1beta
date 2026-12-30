"""Post-hoc typed-route mismatch control; no new fit, no authority claim."""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_typed_space_bank import data,SEEDS
from .typed_space_bank import TypedSpaceBank

def run():
 rows=[]
 for seed in SEEDS:
  fit,cal,hold=data(seed,'structured');bank=TypedSpaceBank(fit,cal);r={}
  for mode in ('right','wrong','unknown'):
   values=[]
   for e in hold:
    k=e.category if mode=='right' else str(1-int(e.category)) if mode=='wrong' else None
    for s in (1,2):
     p=bank.predict(k,e.trace.signals[0],s)
     values.append(dict(group=e.trace.group,step=s,accepted=p.vector is not None,cos=None if p.vector is None else float(p.vector@e.trace.signals[s]),status=p.status,authority=p.execution_permitted))
   r[mode]=dict(n=len(values),accepted=sum(x['accepted']for x in values),correct=sum(x['cos']is not None and x['cos']>=.95 for x in values),authority=sum(x['authority']for x in values),rows=values)
  rows.append(dict(seed=seed,result=r))
 return dict(scope='post-hoc source type gate mismatch on fixed prior held contexts; no learned type or native claim',rows=rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();r=run();a.out.write_text(json.dumps(r,indent=2)+'\n');print([(q['seed'],[(k,v['accepted'],v['correct'])for k,v in q['result'].items()])for q in r['rows']])

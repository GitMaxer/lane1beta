"""Exploratory detached train-only family/provenance classifier on actual B360 receipts.
No change to the organism, scores, or outputs. No held-out fit."""
import json,sys,math
from pathlib import Path
from collections import defaultdict
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def unit(a):
 norm=math.sqrt(dot(a,a))
 return [x/norm for x in a] if norm else None
def run(path):
 data=[json.loads(line)['row'] for line in path.open() if '"stage": "free", "label": "after_B360"' in line]
 assert len(data)==16
 trains=[r for r in data if r['split']=='train' and r['distributions'][0]['eventful']]
 held=[r for r in data if r['split']=='heldout']
 assert len(trains)==len(held)==8
 polemap=defaultdict(set)
 units={}
 for r in trains:
  for i in r['prep'][0]['selected_ids']:polemap[i].add(r['family'])
  vec=unit(r['distributions'][0]['read']['values'])
  if vec is not None:units[r['case_id']]=(r['family'],vec)
 centers={}
 for f in ('A','B'):
  a=[v for g,v in units.values() if g==f]
  centers[f]=unit([sum(x) for x in zip(*a)])
 results=[]
 for r in held:
  prep=r['prep'][0]
  proposed=set.union(set(),*(polemap[i] for i in prep['selected_ids']))
  pole=next(iter(proposed)) if len(proposed)==1 else None
  q=unit(r['distributions'][0]['read']['values'])
  sc={f:dot(q,v) for f,v in centers.items()} if q and r['distributions'][0]['eventful'] else {}
  nn={f:max(dot(q,v) for g,v in units.values() if g==f) for f in ('A','B')} if sc else {}
  results.append({'case':r['case_id'],'family':r['family'],'selected_poles':prep['selected_ids'],'pole_family':pole,'pole_correct':pole==r['family'],
                   'center_scores':sc,'center_family':max(sc,key=sc.get) if sc else None,'nearest_scores':nn,'nearest_family':max(nn,key=nn.get) if nn else None,
                   'actual_exact_eos':r['exact_eos'],'actual_first':r['distributions'][0]['winner']})
 return {'train_pole_family':{str(k):sorted(v)for k,v in polemap.items()},'heldout_rows':results,
         'counts':{key:sum(r[key]==r['family'] for r in results)for key in ('pole_family','center_family','nearest_family')},
         'heldout_n':len(results)}
print(json.dumps({s:run(Path(sys.argv[1])/f'{s}-balanced-main.jsonl') for s in (1913,1921)},indent=2))

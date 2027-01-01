import json
from pathlib import Path
from bench25 import trial
from provider25 import *
from experiments.knowledge_core_unification.hkb.contract import encode,require
fresh=(76301,76303,76309,76313);arms=ARMS+('strict_provisional',)
a={tuple(k):v for k,v in json.loads(Path('calibration.json').read_bytes())['availability']}
for seed in fresh:
 w=build(seed,arms);records=[]
 for c in w['cases']:
  for arm in arms:
   row=trial(w,c,arm,a);records.append(row);print(seed,c['kind'],c['i'],arm,row['asked'],row['status'],row['correct'],row['false'],flush=True)
 for part in (0,1,2):
  rs=[r for r in records if r['case']//3==part]
  raw=encode(dict(seed=seed,part=part,records=rs,initial_paths=tuple(p.wire() for p in w['paths']),memory=w['snapshot'].memory()))
  require(len(raw)<500000,'fresh per-part evidence cap');Path(f'fresh-{seed}-{part}.json').write_bytes(raw)
 print('fresh complete',seed,flush=True)

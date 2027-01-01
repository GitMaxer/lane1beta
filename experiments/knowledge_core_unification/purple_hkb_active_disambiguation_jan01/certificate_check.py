import json
from pathlib import Path
from active import *
from question_certificate import *
from fixtures import *
from experiments.knowledge_core_unification.hkb.contract import encode,require
rows=[]
for seed in HELD:
 w=build(seed);wr=json.loads(Path(f'world-{seed}.json').read_bytes())
 # This is a supplemental deterministic description of final observed support,
 # not selection retuning. Exact unqueried possible-acquisition separation.
 for x in wr['records']:
  support=tuple(Hypothesis(p[0],tuple(p[1]),tuple(p[2]),p[3],tuple(tuple(k) for k in p[4])) for p in x['final_support'])
  budget=max(0,BUDGET-len(x['asked'])) if x['arm']!='all' else 0
  c=certificate(support,x['asked'],budget);require(strong_check(support,x['asked'],budget,c),'certificate mismatch');rows.append(dict(seed=seed,case=x['case'],kind=x['kind'],arm=x['arm'],certificate=c))
 print(seed,'certificate exact',flush=True)
Path('separation-certificates.json').write_bytes(encode(rows))

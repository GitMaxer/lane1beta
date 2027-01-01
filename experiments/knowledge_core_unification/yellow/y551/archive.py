"""Retrospective compute-prior replay on already-evaluated archived candidates.
No new physical tick. Keep every observed miss, exact selection comparison,
and no labels assigned to originally unobserved candidates.
"""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y526.lazy import lazy_select
from experiments.knowledge_core_unification.yellow.y551.prior import defer

def audit(path):
 r=path.read_bytes();d=json.loads(r);assert d['status']=='complete';out=dict(seed=d['seed'],sha=hashlib.sha256(r).hexdigest(),arms=[])
 for a in d['attempts']:
  reps=a.get('representations') or {'fixed':a}
  for name,rep in reps.items():
   if 'preview_stock' not in rep['arms']:continue
   p=rep.get('plan') or a['plans']['fixed'];batches=p['batches'];count=dict(ticks=0,original_actual_previews=0,prior_previews=0,deferral_attempts=0,actual_deferred_refused=0,actual_deferred_qualified=0,selected_changed=0,forced_periodic=0)
   cursor=(0,0)
   for i,x in enumerate(rep['arms']['preview_stock']['records']):
    cs={tuple(c['subset']):c for c in x['candidates']};specs=[]
    for ss,c in cs.items():
     mass=sum((F(*batches[z][cursor[z]]['mass']) for z in ss),F(0));specs.append(dict(subset=ss,mass=(mass.numerator,mass.denominator)))
    original,proof=lazy_select(specs,lambda t:cs[t['subset']])
    assert (original['subset'] if original else None)==x['selected'] and len(proof['tested'])==len(cs)
    gate=defer(cs.get((0,1)),i);available=[(z,) for z in gate if (z,) in cs];ss=[s for s in specs if s['subset'] not in available]
    new,pf=lazy_select(ss,lambda t:cs[t['subset']])
    count['ticks']+=1;count['original_actual_previews']+=len(cs);count['prior_previews']+=len(pf['tested']);count['deferral_attempts']+=len(available)
    count['actual_deferred_refused']+=sum(cs[z]['status']=='refused' for z in available);count['actual_deferred_qualified']+=sum(cs[z]['status']=='qualified' for z in available)
    count['selected_changed']+=((new['subset'] if new else None)!=x['selected'])
    if i%3==2 and cs.get((0,1)) is not None:count['forced_periodic']+=1
    cursor=tuple(x['receipt']['cursor'])
   out['arms'].append(dict(source=a['source'],representation=name,**count))
 return out
if __name__=='__main__':print(json.dumps([audit(Path(x)) for x in sys.argv[1:]],indent=2))

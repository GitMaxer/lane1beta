"""Detached exact map and geometric frontier on previously stored native
positive afferent observations. No new physical or speech claims."""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import unpack
from experiments.knowledge_core_unification.yellow.y544.geometry import frontier
def positive(t):
 w=unpack(t['w_syn']);m=unpack(t['mask'])
 assert w.shape==(t['k'],t['d']) and m.shape==(t['d'],)
 a=[]
 for b in range(t['k']):
  ix=np.flatnonzero(m==b)
  if len(ix):
   j=int(ix[np.argmax(w[b,ix])]);v=float(w[b,j])
   if v>1e-6:a.append((b,j,v))
 return tuple(a)
def dct(o):
 return dict(widths=list(o.widths),batches=list(o.batches),max_batches=max(o.batches),sum_batches=sum(o.batches),reciprocal=[o.reciprocal.numerator,o.reciprocal.denominator])
def audit(path):
 r=path.read_bytes();x=json.loads(r);assert x['status']=='complete'
 g=[positive(t) for t in x['trees']];out=dict(seed=x['seed'],archive_sha=hashlib.sha256(r).hexdigest(),valid=[len(v) for v in g],sources=[])
 for a in x['attempts']:
  p=a.get('plan') or a['plans']['fixed'];support=[sum(len(b['positions']) for b in row) for row in p['batches']]
  q=frontier(g,support);base=q['baseline'];assert list(base.batches)==[len(z) for z in p['batches']]
  assert all(len(p['gains'][z])==base.widths[z] for z in range(2))
  out['sources'].append(dict(source=a['source'],support=support,options=q['options'],pareto_count=len(q['pareto']),baseline=dct(base),**{k:dct(q[k]) for k in ('latency_first','precision_noninferior','geometry_budget_10pct')}))
 return out
if __name__=='__main__':print(json.dumps([audit(Path(x)) for x in sys.argv[1:]],indent=2))

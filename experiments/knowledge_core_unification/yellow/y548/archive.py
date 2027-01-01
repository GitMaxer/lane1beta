"""Retrospective whole-facet noninferior geometry using actual stored maps."""
import json,sys,hashlib
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y544.archive import positive
from experiments.knowledge_core_unification.yellow.y548.grouped import select
def audit(path):
 r=path.read_bytes();d=json.loads(r);assert d['status']=='complete';g=[positive(t) for t in d['trees']]
 out=dict(seed=d['seed'],sha=hashlib.sha256(r).hexdigest(),sources=[])
 for a in d['attempts']:
  p=a.get('plan') or a['plans']['fixed'];support=[tuple(i for b in row for i in b['positions']) for row in p['batches']]
  c=select(g,support)
  assert all(tuple(tuple(b['positions']) for b in p['batches'][z])==x.old_bins for z,x in enumerate(c))
  out['sources'].append(dict(source=a['source'],zones=[x.report() for x in c]))
 return out
if __name__=='__main__':print(json.dumps([audit(Path(x)) for x in sys.argv[1:]],indent=2))

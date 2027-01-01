"""Retrospective whole-facet geometry vs exact existing native batch plans."""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y546.facets import pack,split_count,contiguous

def audit(path):
 r=path.read_bytes();d=json.loads(r);assert d['status']=='complete';out=dict(seed=d['seed'],sha=hashlib.sha256(r).hexdigest(),sources=[])
 for a in d['attempts']:
  p=a.get('plan') or a['plans']['fixed'];q=[]
  for z,batches in enumerate(p['batches']):
   bins=tuple(tuple(b['positions']) for b in batches);pos=tuple(i for b in bins for i in b);g=p['gains'][z]
   c=contiguous(pos,g);assert c['bins']==bins
   try:o=pack(pos,g)
   except ValueError as ex:q.append(dict(zone=z,status='refused',reason=str(ex),old_batches=len(bins),old_splits=split_count(bins)));continue
   q.append(dict(zone=z,status='detached',old_batches=len(bins),new_batches=o['count'],old_splits=split_count(bins),new_splits=split_count(o['bins']),old_reciprocal=[c['bound'].numerator,c['bound'].denominator],new_reciprocal=[o['bound'].numerator,o['bound'].denominator],states=o['states']))
  out['sources'].append(dict(source=a['source'],zones=q))
 return out
if __name__=='__main__':print(json.dumps([audit(Path(x)) for x in sys.argv[1:]],indent=2))

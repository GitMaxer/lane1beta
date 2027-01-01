"""Reproduce the exact bounded choice on previously saved exhaustive actual
Y542 shadow labels. Only the known fixed schedule enters the optimistic bound.
Retrospective replay has zero new native computations and grants no event.
"""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y543.bound import plan
from experiments.knowledge_core_unification.yellow.y542.horizon import choose
S=((0,1),(0,),(1,))
def nominal(b,c,s):
 m=sum((F(*b[z][c[z]]['mass']) for z in s),F(0));return [m.numerator,m.denominator]
def after(c,s):return tuple(j+int(z in s) for z,j in enumerate(c))
def optimistic(b,c,ss):
 q=after(c,ss)
 return [dict(subset=t,mass=nominal(b,q,t)) for t in S if all(q[z]<len(b[z]) for z in t)]
def first_specs(b,c,subsets):
 return [dict(subset=s,mass=nominal(b,c,s),possible_second=optimistic(b,c,s)) for s in subsets]
def audit(path):
 raw=path.read_bytes();d=json.loads(raw);out=dict(seed=d['seed'],status=d['status'],archive_sha=hashlib.sha256(raw).hexdigest(),arms=[])
 for a in d['attempts']:
  if not a['arms']:continue
  rows=a['arms']['preview_horizon2']['records'];b=a['plans']['fixed']['batches'];cursor=(0,0)
  counts=dict(committed=len(rows),baseline_first=0,baseline_second=0,bounded_first=0,bounded_second=0,skipped_proofs=0,exact_selections=0,wait=0)
  for r in rows:
   cand={tuple(x['subset']):x for x in r['candidates']}
   specs=first_specs(b,cursor,list(cand))
   def ef(s):return cand[s['subset']]
   def ks(c):
    q=after(cursor,tuple(c['subset']))
    return [dict(subset=tuple(y['subset']),mass=nominal(b,q,tuple(y['subset']))) for y in c['second']]
   def es(c,s):return next(y for y in c['second'] if tuple(y['subset'])==s['subset'])
   x,y,proof=plan(specs,ef,ks,es)
   u,v=choose(list(cand.values()))
   assert (x,y)==(u,v)
   assert r['selected']==(x['subset'] if x else None) and r['lazy']['selected_future']==(y['subset'] if y else None)
   counts['baseline_first']+=len(cand)
   counts['baseline_second']+=sum(len(c['second']) for c in cand.values())
   counts['bounded_first']+=sum(p['status']=='evaluated' and p['stage']=='first' for p in proof)
   counts['bounded_second']+=sum(p['status']=='evaluated' and p['stage']=='second' for p in proof)
   counts['skipped_proofs']+=sum(p['status']=='dominated' for p in proof)
   counts['exact_selections']+=1;counts['wait']+=bool(x is not None and not x['subset'])
   cursor=tuple(r['receipt']['cursor'])
  out['arms'].append(dict(source=a['source'],**counts))
 return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))

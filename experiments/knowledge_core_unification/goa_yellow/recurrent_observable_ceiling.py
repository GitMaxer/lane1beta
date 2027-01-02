"""Finite two-stage observable-policy hindsight ceiling, no deployable policy output.

Each stage uses a deterministic mapping of the *entire ordered visible scalar
feature menu*, with no hidden row/family/owner IDs or actual outcomes as
features. Enumerate root signature action assignments; group resulting
second states by observable signature and optimize one common second action
per group. Diagnostic upper bound on this finite sample, not training.
"""
import argparse,json,gzip,itertools
from collections import defaultdict,Counter
from pathlib import Path
from hashlib import sha256
def read(p):
 with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return json.load(f)
def signature(n,info):
 f=tuple(tuple(sorted(a['features'].items())) for a in n['actions'])
 return (n['quality'],n.get('info',{}).get('complete',False),f) if info else (n['quality'],f)
def one(n,i):
 return n['quality'] if i<0 else n['actions'][i]['child']['quality']
def exhaustive(rows,info,max_assignments=200000):
 roots=defaultdict(list)
 for r in rows:roots[signature(r['tree'],info)].append(r['tree'])
 groups=list(roots.values())
 sizes=[len(g[0]['actions'])+1 for g in groups]
 total=1
 for v in sizes:total*=v
 first_only=sum(max(sum(one(n,j) for n in g) for j in range(-1,len(g[0]['actions']))) for g in groups)
 oracle1=sum(max(one(n,j) for j in range(-1,len(n['actions']))) for g in groups for n in g)
 oracle2=sum(max([n['quality']]+[max([a['child']['quality']]+[z['child']['quality'] for z in a['child']['actions']]) for a in n['actions']]) for g in groups for n in g)
 if total>max_assignments:return dict(root_signatures=len(groups),root_assignments=total,enumerated=False,one_step_ceiling=first_only,oracle1=oracle1,oracle2=oracle2)
 best=-1
 for choice in itertools.product(*(range(-1,s-1) for s in sizes)):
  stopped=0;second=defaultdict(list)
  for g,j in zip(groups,choice):
   for n in g:
    if j<0:stopped+=n['quality']
    else:
     ch=n['actions'][j]['child'];second[signature(ch,info)].append(ch)
  value=stopped+sum(max(sum(one(n,j) for n in g) for j in range(-1,len(g[0]['actions']))) for g in second.values())
  best=max(best,value)
 return dict(root_signatures=len(groups),root_assignments=total,enumerated=True,one_step_ceiling=first_only,two_stage_ceiling=best,oracle1=oracle1,oracle2=oracle2)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--info',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 d={'base':{k:exhaustive(v,False) for k,v in read(a.base)['parts'].items()},'info':{k:exhaustive(v,True) for k,v in read(a.info)['parts'].items()},'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest()}
 Path(a.output).write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');print(json.dumps(d,indent=2))

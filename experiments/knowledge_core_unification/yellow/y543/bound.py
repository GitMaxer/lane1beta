"""Exact optimistic lexicographic lower bounds for two-slot physical preview.
Only fixed, nominal mass and possible batch IDs are used for first bound.
Actual candidate qualification and represented cost remain caller-owned.
No skipped candidate is assigned a physical label.
"""
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y542.horizon import key

def rational(v):
 if len(v)!=2 or any(type(i) is not int for i in v) or v[1]<=0 or F(*v)<0:raise ValueError('exact nonnegative mass')
 return F(*v)
def subset(x):
 s=tuple(x)
 if s!=tuple(sorted(set(s))) or any(type(i) is not int or i not in (0,1) for i in s):raise ValueError('fixed subset')
 return s
def lower(s,m,t,n,tonic=0):
 return (-len(s)-len(t),-len(s),m+n,tonic,s,t)
def serialize(k):return [k[0],k[1],[k[2].numerator,k[2].denominator],k[3],list(k[4]),list(k[5])]
def validate_result(v,s,m):
 if tuple(v['subset'])!=s or v['status'] not in ('qualified','refused'):raise ValueError('actual subset verdict required')
 if type(v['cost_tonic']) is not int or v['cost_tonic']<0 or rational(v['cost_branch'])<0:raise ValueError('actual nonnegative cost')
 if v['status']=='qualified' and rational(v['cost_branch'])!=m:raise ValueError('qualified realized nominal mass')
def plan(first,eval_first,known_second,eval_second):
 """first specs include hypothetical all possible second specs; caller
 known_second returns actual feasible subset of that superset after first.
 eval_second supplies actual native candidate only. No callbacks for skips.
 """
 work=[];seen=set()
 for x in first:
  s=subset(x['subset']);m=rational(x['mass'])
  if s in seen or bool(s)!=(m>0):raise ValueError('unique exact first spec')
  seen.add(s);future={}
  for y in x['possible_second']:
   t=subset(y['subset']);n=rational(y['mass'])
   if not t or t in future or n<=0:raise ValueError('unique exact nonempty second spec')
   future[t]=n
  best_lb=min([lower(s,m,(),F(0))]+[lower(s,m,t,n) for t,n in future.items()])
  work.append((best_lb,s,m,future,x))
 work.sort(key=lambda i:i[0]);best=None;bestfuture=None;bk=None;proof=[]
 for lb,s,m,future,x in work:
  if bk is not None and lb>=bk:
   proof.append(dict(stage='first',subset=list(s),status='dominated',lower=serialize(lb),incumbent=serialize(bk)));continue
  c=eval_first(x);validate_result(c,s,m);proof.append(dict(stage='first',subset=list(s),status='evaluated'))
  if c['status']!='qualified':continue
  k=key(c,None)
  if bk is None or k<bk:best,bestfuture,bk=c,None,k
  actual=[]
  used=set()
  for y in known_second(c):
   t=subset(y['subset']);n=rational(y['mass'])
   if t in used or t not in future or future[t]!=n:raise ValueError('actual second must lie in sealed optimistic superset')
   used.add(t);actual.append((lower(s,m,t,n,c['cost_tonic']),t,n,y))
  actual.sort(key=lambda i:i[0])
  for lb2,t,n,y in actual:
   if lb2>=bk:
    proof.append(dict(stage='second',first=list(s),subset=list(t),status='dominated',lower=serialize(lb2),incumbent=serialize(bk)));continue
   f=eval_second(c,y);validate_result(f,t,n);proof.append(dict(stage='second',first=list(s),subset=list(t),status='evaluated'))
   if f['status']=='qualified':
    k=key(c,f)
    if k<bk:best,bestfuture,bk=c,f,k
 return best,bestfuture,proof

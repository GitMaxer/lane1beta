"""Finite exact structural cover. No unmeasured values, target labels, or inferred facts."""
from dataclasses import dataclass
from itertools import combinations
from hashlib import sha256
import random,time
from experiments.knowledge_core_unification.hkb.contract import require
from model32 import N,IDS
from factor import sha
ALL=(1<<N)-1
@dataclass(frozen=True)
class Masks:
 before:int
 after:int
 def __post_init__(self):require(type(self.before)is int and type(self.after)is int and 0<=self.before<=ALL and 0<=self.after<=ALL,'invalid finite observed facet mask')
 def add(self,actions):
  x,y=self.before,self.after
  for side,j in actions:
   require(type(side)is int and side in (0,1) and type(j)is int and 0<=j<N,'invalid facet action');require(not ((x if side==0 else y)&(1<<j)),'already observed facet action')
   if side==0:x|=1<<j
   else:y|=1<<j
  return Masks(x,y)
def from_pair(pair):return Masks(sum(1<<IDS[i] for i,*_ in pair.before.rows),sum(1<<IDS[i] for i,*_ in pair.after.rows))
def requirements(models,types):
 require(type(types)is tuple and 2<=len(types)<=3 and len(set(types))==len(types) and all(type(t)is int and 0<=t<len(models) for t in types),'complete distinct rival type set required')
 deps=tuple(tuple(sum(1<<k for k in p['blocks']) for p in models[t]['parts']) for t in types)
 require(all(len(x)==N and all(0<d<=ALL for d in x) for x in deps),'typed frozen sparse dependencies required')
 return tuple((types[i],types[j],tuple(a|b for a,b in zip(deps[i],deps[j],strict=True))) for i in range(len(types)) for j in range(i+1,len(types)))
def structural(m,req):
 n=m.before.bit_count();k=m.after.bit_count();rows=[];deficit=max(0,5-n)+max(0,5-k)
 for t,u,deps in req:
  common=tuple(j for j,d in enumerate(deps) if m.after&(1<<j) and m.before&d==d);need=max(3,(k+1)//2);lack=max(0,need-len(common));deficit+=lack;rows.append((t,u,common,need,lack))
 return dict(supported=deficit==0,deficit=deficit,before=n,after=k,pairs=tuple(rows))
def clean_actions(m,available):
 require(type(available)is tuple and len(available)<=2*N and len(set(available))==len(available),'duplicate/nonfinite available actions')
 for side,j in available:
  require(type(side)is int and side in (0,1) and type(j)is int and 0<=j<N,'invalid available facet');require(not ((m.before if side==0 else m.after)&(1<<j)),'offer includes already observed facet')
 return tuple(sorted(available))
def exact(m,req,available):
 a=clean_actions(m,available);tested=0
 for k in range(len(a)+1):
  for s in combinations(a,k):
   tested+=1
   if structural(m.add(s),req)['supported']:return s,tested
 return None,tested
def choose(m,req,available,budget,method,seed):
 require(type(budget)is int and 0<=budget<=2*N and method in ('exact','greedy','static','random','available','none'),'typed budget/policy')
 a=clean_actions(m,available);t0=time.perf_counter_ns();minimum,tested=exact(m,req,a);oracle_ns=time.perf_counter_ns()-t0;t1=time.perf_counter_ns();start=structural(m,req);used=();visits=0
 if method=='available':used=a;status='planned' if a else 'already_supported'
 elif start['supported']:status='already_supported'
 elif method=='none':status='no_acquisition'
 elif method=='exact':
  used=minimum if minimum is not None and len(minimum)<=budget else ();status='planned' if used else 'unavailable_or_budget'
 else:
  seq=list(a)
  if method=='random':random.Random(seed).shuffle(seq)
  while seq and len(used)<(len(a) if method=='available' else budget) and not structural(m.add(used),req)['supported']:
   if method=='greedy':
    ranked=[]
    for x in seq:
     q=structural(m.add(used+(x,)),req);visits+=1;ranked.append((q['deficit'],x))
    x=min(ranked)[1];seq.remove(x)
   else:x=seq.pop(0)
   used+=(x,)
  status='planned' if used else 'unavailable_or_budget'
 end=structural(m.add(used),req);return dict(method=method,status=status,start=start,end=end,actions=used,available=a,budget=budget,minimum=None if minimum is None else len(minimum),exact_subsets_tested=tested,greedy_visits=visits,oracle_ns=oracle_ns,selection_ns=time.perf_counter_ns()-t1+(oracle_ns if method=='exact' else 0),source_authority=False,execution_permitted=False)

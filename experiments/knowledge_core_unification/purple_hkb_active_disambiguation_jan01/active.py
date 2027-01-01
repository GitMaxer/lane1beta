"""Experimental active query-scoped source evidence acquisition; no path fact writes."""
from collections import Counter
from itertools import combinations,product
from dataclasses import dataclass
from math import prod
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.body import _receipt,_id
from experiments.knowledge_core_unification.hkb.superposition import _probe
from lineage import full
from deep import graph,dp
from snapshot_graph import GraphSnapshot
from factor import sha
from panel import PRED
QUESTIONS=('context','role0','role1','role2','role3','middle','endpoint')
OROLES=('query','observed-value')
OPRED=tuple('observe-'+q for q in QUESTIONS)
BUDGET=3

@dataclass(frozen=True)
class Hypothesis:
 context:str
 roles:tuple
 nodes:tuple
 endpoint:str
 edges:tuple
 def val(self,q):
  return self.context if q=='context' else self.endpoint if q=='endpoint' else self.nodes[2] if q=='middle' else self.roles[int(q[-1])]
 def wire(self):return (self.context,self.roles,self.nodes,self.endpoint,self.edges)

def enumerate_complete(snapshot,q):
 snapshot.current();g=graph(snapshot,q);r,_,_=dp(g);out=[]
 if g['unresolved'] or g['cycles']:return g,r,()
 def walk(s,root,ids,rs,ns):
  if s in g['terminals']:
   if g['terminals'][s]['eligible']:
    p=g['sources'][g['terminals'][s]['source']]
    out.append(Hypothesis(root[0],rs,ns,p['target'],ids))
   return
  for i,t in g['trans'][s]:
   p=g['sources'][i];walk(t,root,ids+(tuple(p['key']),),rs+(p['key'][3],),ns+(t[1],))
 for s in g['roots']:walk(s,s,(),(),(s[1],))
 require(len(out)==r['count'] and len({p.wire() for p in out})==len(out),'exact path roster incomplete')
 require(len(out)<=64,'active path budget');snapshot.current();return g,r,tuple(out)

def obs_key(scope,qid,name):require(name in QUESTIONS,'unknown question');return (scope,'query-evidence',0,'observe-'+name,OROLES[0],qid,OROLES[1])
def read_obs(body,scope,qid,name):
 body._source_ready();st=body._state();k=obs_key(scope,qid,name);f=full(body.owner,k);e=f.evidence
 # Exact current active source rows for this query's typed key; include weak competitor.
 raw=[];post=Counter()
 for pin,row in body.owner._active.values():
  if k[:-1] in tuple(body.owner._keys(row)):
   require(body.owner._atlas.current(body.owner._owner,pin),'stale observation receipt');post[_id(row.scope,row.event)]+=1
   if row.present:raw.append((row.right,_receipt(pin),row.group))
 require(dict(post)==dict(body.owner._postings.get(k[:-1],{}))==dict(body.gate.incidence.postings.get(k[:-1],{})),'incomplete query observation roster')
 require(len(raw)<=32,'query observation witness cap')
 raw=tuple(sorted(raw));qualified=e.status=='observed' and e.identity is not None and len(e.groups)>=2 and bool(e.pins)
 conflict=len({x[0] for x in raw})>1 or e.status in ('conflict','contradictory')
 status='conflict' if conflict else 'qualified' if qualified and raw and all(x[0]==e.identity for x in raw) else 'weak' if raw else 'unavailable'
 body._source_ready();require(body._state()==st,'observation epoch changed')
 return dict(name=name,key=k,status=status,value=e.identity if status=='qualified' else None,pins=e.pins,groups=e.groups,raw=raw)

def narrow(paths,obs):
 support=tuple(paths)
 for x in obs:
  if x['status']=='conflict':return (), 'conflicting_observations'
  if x['status']=='qualified':support=tuple(p for p in support if p.val(x['name'])==x['value'])
 if not support:return support,'no_eligible_path'
 return support,'candidate_only' if len(support)==1 else 'ambiguous_paths'

def independently_filter(paths,obs):
 if any(x['status']=='conflict' for x in obs):return (), 'conflicting_observations'
 rules={x['name']:x['value'] for x in obs if x['status']=='qualified'}
 result=tuple(p for p in paths if all(p.val(k)==v for k,v in rules.items()))
 return result, 'no_eligible_path' if not result else 'candidate_only' if len(result)==1 else 'ambiguous_paths'

def expected_partition(paths,subset,avail):
 """Exact independent-Bernoulli development availability model; no target truth."""
 # objective expected unique probability and residual candidate size, uniform prior.
 n=len(paths);unique=remain=0.;ops=0
 if not n:return (0.,0.,0)
 for mask in product((False,True),repeat=len(subset)):
  active=tuple(k for k,yes in zip(subset,mask) if yes);weight=prod(avail[k] if yes else 1-avail[k] for k,yes in zip(subset,mask))
  groups=Counter(tuple(p.val(k) for k in active) for p in paths);ops+=n
  unique+=weight*sum(v==1 for v in groups.values())/n;remain+=weight*sum(v*v for v in groups.values())/n
 return unique,remain,ops

def static_best(paths,avail,budget=BUDGET):
 scores=[];ops=0
 for subset in combinations(QUESTIONS,budget):
  u,r,n=expected_partition(paths,subset,avail);ops+=n;scores.append((-u,r,subset))
 return min(scores)[2],ops

def greedy(paths,asked,avail):
 scores=[];ops=0
 for k in QUESTIONS:
  if k in asked:continue
  u,r,n=expected_partition(paths,(k,),avail);ops+=n;scores.append((-u,r,k))
 return min(scores)[2],ops

def rank_gain(paths,asked,avail):
 # prefer expected pairwise separation, tie by unique fraction. Distinct from greedy singleton priority.
 scores=[];ops=0
 for k in QUESTIONS:
  if k in asked:continue
  u,r,n=expected_partition(paths,(k,),avail);ops+=n;scores.append((r,-u,k))
 return min(scores)[2],ops

def frame(snapshot,q,scope,qid,asked):
 snapshot.current();require(type(scope)is str and type(qid)is str and len(asked)<=len(QUESTIONS) and len(set(asked))==len(asked) and set(asked)<=set(QUESTIONS),'invalid observation request roster');st=snapshot.body._state();g,r,paths=enumerate_complete(snapshot,q);obs=tuple(read_obs(snapshot.body,scope,qid,k) for k in asked)
 # guard against omitted acquired competitor/other typed evidence; exactly all current observed probe records
 unseen=tuple(read_obs(snapshot.body,scope,qid,k) for k in QUESTIONS if k not in asked)
 require(all(not x['raw'] for x in unseen),'unlisted current query observation')
 if g['unresolved'] or g['cycles']:support,status=(),r['status']
 else:support,status=narrow(paths,obs)
 require(snapshot.body._state()==st,'source changed in active frame')
 return dict(owner=snapshot.body._namespace(),state=st,graph_scope=snapshot.scope,query_scope=scope,query=qid,request_sha=sha((q['depth'],q['contexts'],q['start'],q['schedule'],q['cue'].rows)),graph_snapshot_sha=snapshot.snapshot_sha,observations=obs,pre_count=len(paths),remaining=len(support),support=tuple(p.wire() for p in support),status=status,source_authority=False,execution_permitted=False)
def verify(body,scope,q,evidence_scope,qid,asked,wire):
 require(type(wire)is bytes and 0<len(wire)<=500000,'active frame wire cap');current=GraphSnapshot(body,scope);expected=encode(frame(current,q,evidence_scope,qid,asked));require(expected==wire,'stale/incomplete active frame');return True

def lookahead(paths,asked,avail,budget):
 """Complete finite-horizon expected-uniqueness/remaining support optimizer under
 development availability model; cost is explicit path comparisons."""
 cache={};ops=0
 def solve(ps,remaining,t):
  nonlocal ops
  key=(ps,remaining,t)
  if key in cache:return cache[key]
  n=len(ps)
  if n<=1 or not t or not remaining:return (float(n==1),float(n),None)
  scores=[]
  for k in remaining:
   left=tuple(x for x in remaining if x!=k)
   groups={}
   for p in ps:groups.setdefault(p.val(k),[]).append(p)
   ops+=n
   u,r,_=solve(ps,left,t-1);total_u=(1-avail[k])*u;total_r=(1-avail[k])*r
   for group in groups.values():
    z,v,_=solve(tuple(group),left,t-1);factor=avail[k]*len(group)/n;total_u+=factor*z;total_r+=factor*v
   scores.append((-total_u,total_r,k))
  u,r,k=min(scores);out=(-u,r,k);cache[key]=out;return out
 _,_,k=solve(tuple(paths),tuple(x for x in QUESTIONS if x not in asked),budget);return k,ops

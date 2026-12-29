"""Experimental evidence-addressed factor store; synthetic source authority only."""
from dataclasses import dataclass
from collections import defaultdict
import hashlib,json
import numpy as np
from virtual_geometry import A,V,Algebra

UNKNOWN=-2
ABSENT=-1
@dataclass(frozen=True,slots=True)
class Event:
 scope:str
 event_id:str
 subject:str
 expected:int
 op:str
 axes:tuple=()
 facts:tuple=()

@dataclass(frozen=True,slots=True)
class Snapshot:
 scope:str
 subject:str
 rev:int
 axes:tuple
 facts:tuple
 active:bool
 event_id:str

@dataclass(frozen=True,slots=True)
class Answer:
 kind:str
 value:int|None
 source_revision:tuple|None
 model_id:str|None=None
 evidence_digest:str|None=None

@dataclass(slots=True)
class Law:
 scope:str
 relation:str
 version:int
 model:Algebra
 deps:dict
 digest:str
 stale:bool=False
 @property
 def model_id(self):return f"{self.scope}:{self.relation}:{self.version}"

class Store:
 def __init__(self,max_events=100_000):
  self.max_events=max_events;self.events={};self.latest={};self.history={};self.post=defaultdict(set)
  self.laws={};self.active_laws={};self.dependent=defaultdict(set)
 def _check(self,e):
  if not isinstance(e,Event) or not all(isinstance(z,str) and z for z in [e.scope,e.event_id,e.subject]):raise ValueError("identity")
  if type(e.expected) is not int or e.expected< -1:raise ValueError("expected")
  if e.op not in ('append','refine','correct','retract'):raise ValueError("op")
  if not isinstance(e.axes,tuple) or not isinstance(e.facts,tuple):raise ValueError("immutable")
  for rows in [e.axes,e.facts]:
   if any(type(r) is not tuple or len(r)!=2 for r in rows) or len({r[0]for r in rows})!=len(rows):raise ValueError("duplicate or malformed")
  for a,v in e.axes:
   if type(a) is not int or not 0<=a<A or type(v) is not int or not ABSENT<=v<V:raise ValueError("axis")
  for k,v in e.facts:
   if type(k) is not str or not k or type(v) is not int or not ABSENT<=v<5:raise ValueError("fact")
  if e.op=='retract' and (e.axes or e.facts):raise ValueError("retract payload")
 def _fingerprint(self,s,relation):
  f=dict(s.facts);return (s.axes,f.get(relation,UNKNOWN),s.active)
 def apply(self,e):
  self._check(e)
  eid=(e.scope,e.event_id);key=(e.scope,e.subject)
  if eid in self.events:
   old,result=self.events[eid]
   if old!=e:raise ValueError("event ID conflict")
   return result
  if len(self.events)>=self.max_events:raise ValueError("history horizon")
  old=self.latest.get(key)
  if e.op=='append':
   if old is not None or e.expected!=-1:raise ValueError("append conflict")
   axes=[UNKNOWN]*A;facts={};rev=0
  else:
   if old is None or not old.active or e.expected!=old.rev:raise ValueError("stale or inactive")
   axes=list(old.axes);facts=dict(old.facts);rev=old.rev+1
  for a,v in e.axes:
   prior=axes[a]
   if e.op=='refine' and prior!=UNKNOWN and prior!=v:raise ValueError("refine conflict")
   if e.op=='correct' and prior==UNKNOWN:raise ValueError("correction requires observed source")
   axes[a]=v
  for k,v in e.facts:
   prior=facts.get(k,UNKNOWN)
   if e.op=='refine' and prior!=UNKNOWN and prior!=v:raise ValueError("fact conflict")
   if e.op=='correct' and prior==UNKNOWN:raise ValueError("correction requires observed endpoint")
   facts[k]=v
  # Fully validated immutable candidate. No mutation before this step.
  s=Snapshot(e.scope,e.subject,rev,tuple(axes),tuple(sorted(facts.items())),e.op!='retract',e.event_id)
  if old is not None and old.active:
   for a,v in enumerate(old.axes):
    if v!=UNKNOWN and (not s.active or s.axes[a]!=v):self.post[(e.scope,a,v)].remove(e.subject)
  if s.active:
   for a,v in enumerate(s.axes):
    if v!=UNKNOWN and (old is None or not old.active or old.axes[a]!=v):self.post[(e.scope,a,v)].add(e.subject)
  self.latest[key]=s;self.history[(e.scope,e.subject,rev)]=s;self.events[eid]=(e,s)
  for mid in self.dependent.get(key,()):
   m=self.laws[mid]
   if self._fingerprint(s,m.relation)!=m.deps[key]:m.stale=True
  return s
 def exact_lookup(self,scope,filters):
  if not filters:raise ValueError("bounded predicate required")
  seen=set();lists=[]
  for a,v in filters:
   if type(a) is not int or type(v) is not int or not 0<=a<A or not ABSENT<=v<V or a in seen:raise ValueError("predicate")
   seen.add(a);lists.append(self.post.get((scope,a,v),set()))
  return tuple(sorted(set.intersection(*lists)))
 def qualify(self,scope,relation,version,fit,qual,p=5):
  if type(version) is not int or version<0 or p not in (2,3,5) or type(relation) is not str or not relation:raise ValueError("model")
  key=(scope,relation,version)
  if key in self.laws or (scope,relation) in self.active_laws and version<=self.active_laws[(scope,relation)]:raise ValueError("model version")
  fit=tuple(fit);qual=tuple(qual)
  if not fit or not qual or len(set(fit))!=len(fit) or len(set(qual))!=len(qual) or set(fit)&set(qual):raise ValueError("source partition")
  deps={};rows=[]
  for group in (fit,qual):
   X=[];Y=[]
   for subject in group:
    s=self.latest.get((scope,subject))
    if s is None or not s.active or any(v<0 for v in s.axes):raise ValueError("source incomplete")
    value=dict(s.facts).get(relation,UNKNOWN)
    if not 0<=value<p:raise ValueError("endpoint absent")
    X.append(s.axes);Y.append((value,value));deps[(scope,subject)]=self._fingerprint(s,relation)
   rows.append((np.asarray(X),np.asarray(Y)))
  # Trusted source fixture, each source snapshot already observed; duplicate
  # columns are compatibility with exact solver, NOT independent witnesses.
  model=Algebra(rows[0][0],rows[0][1],p,rows[1][0],rows[1][1])
  q=model.point(rows[1][0])
  if len(q)<32 or (q>=0).sum()<32 or np.any((q>=0)&(q!=rows[1][1][:,0])):raise ValueError("law not qualified")
  digest=hashlib.sha256(json.dumps(sorted((k, v, self.latest[k].rev,self.latest[k].event_id) for k,v in deps.items()),separators=(',',':')).encode()).hexdigest()
  law=Law(scope,relation,version,model,deps,digest)
  self.laws[key]=law;self.active_laws[(scope,relation)]=version
  for k in deps:self.dependent[k].add(key)
  return law
 def query(self,scope,subject,relation,closed_schema=False):
  s=self.latest.get((scope,subject))
  if s is None or not s.active:return Answer("unknown",None,None)
  ref=(scope,subject,s.rev)
  value=dict(s.facts).get(relation,UNKNOWN)
  if value==ABSENT:return Answer("observed_absence",None,ref)
  if value>=0:return Answer("observed",value,ref)
  version=self.active_laws.get((scope,relation))
  if version is None:return Answer("unknown",None,ref)
  law=self.laws[(scope,relation,version)]
  if law.stale or ABSENT in s.axes or (UNKNOWN in s.axes and not closed_schema):return Answer("unknown",None,ref)
  sets=[(v,) if v!=UNKNOWN else tuple(range(V)) for v in s.axes]
  v=law.model.partial(sets)
  if v<0:return Answer("unknown",None,ref)
  return Answer("conditional_known_schema",v,ref,law.model_id,law.digest)

"""Experimental source-scoped dynamic law store with explicit enrollment."""
import hashlib,json
from dataclasses import dataclass,field
import numpy as np
from knowledge_store import Store,Event,Snapshot,Answer,UNKNOWN,ABSENT,A
from online_algebra import Schema,OnlineBasis
from compiled_atoms import CompiledAtoms

class DynamicStore(Store):
 def __init__(self,max_events=100_000):
  super().__init__(max_events);self.schemas={}
 def init_scope(self,scope):
  if scope in self.schemas:raise ValueError("scope exists")
  self.schemas[scope]=Schema()
 def _check(self,e):
  if e.scope not in self.schemas:raise ValueError("unknown scope")
  # Same immutable/revision/fact validation, then scope dynamic domains.
  # Base class checks up to 15; use temporary validation event with valid
  # projected coordinate values only after validating their actual schema.
  for row in e.axes:
   if type(row)is not tuple or len(row)!=2:raise ValueError("axis row")
   a,v=row
   if type(a)is not int or not 0<=a<A or type(v)is not int or not ABSENT<=v<self.schemas[e.scope].counts[a]:raise ValueError("axis")
  from dataclasses import replace
  super()._check(replace(e,axes=tuple((a,min(v,15))for a,v in e.axes)))
 def exact_lookup(self,scope,filters):
  if scope not in self.schemas or not filters:raise ValueError("scope/predicate")
  sets=[];seen=set()
  for a,v in filters:
   if type(a)is not int or type(v)is not int or not 0<=a<A or not ABSENT<=v<self.schemas[scope].counts[a] or a in seen:raise ValueError("predicate")
   seen.add(a);sets.append(self.post.get((scope,a,v),set()))
  return tuple(sorted(set.intersection(*sets)))

@dataclass
class Head:
 scope:str
 relation:str
 basis:OnlineBasis
 fit:set=field(default_factory=set)
 qual:set=field(default_factory=set)
 rows:dict=field(default_factory=dict)
 fingerprints:dict=field(default_factory=dict)
 dirty:bool=True
 compiled:CompiledAtoms|None=None
 version:int=0
 digest:str|None=None
 receipt_history:list=field(default_factory=list)
 def current(self):return not self.dirty and self.compiled is not None and self.compiled.current
 @property
 def model_id(self):return f"{self.scope}:{self.relation}:{self.version}"

class Fabric:
 def __init__(self,max_events=100000):
  self.store=DynamicStore(max_events);self.heads={};self.dep={}
 def init_scope(self,scope):self.store.init_scope(scope)
 def init_head(self,scope,relation):
  key=(scope,relation)
  if scope not in self.store.schemas or key in self.heads:raise ValueError("head")
  s=self.store.schemas[scope];local=Schema();local.counts=s.counts.copy();local.ids=s.ids.copy()
  self.heads[key]=Head(scope,relation,OnlineBasis(local,cap=8192));return self.heads[key]
 def _snapshot(self,h,subject):
  return self.store.latest.get((h.scope,subject))
 def _info(self,h,s):
  if s is None or not s.active:return None
  y=dict(s.facts).get(h.relation,UNKNOWN)
  if y<0 or any(v<0 for v in s.axes):return None
  return s.axes,y
 def _fingerprint(self,h,s):
  info=self._info(h,s)
  return None if info is None else info
 def _fit_sync(self,h,subject,s):
  new=self._info(h,s);old=h.rows.get(subject)
  if old is not None:
   rec=h.basis.records[old]
   if new is not None and rec.x==new[0]:
    if rec.y!=new[1]:h.basis.apply(f"correct:{subject}:{s.rev}",old,"correct",rec.rev,y=new[1])
    return
   h.basis.apply(f"retract:{subject}:{s.rev}",old,"retract",rec.rev)
   del h.rows[subject]
  if new is not None:
   row=f"{subject}@{s.rev}"
   h.basis.apply(f"observe:{row}",row,"append",-1,new[0],new[1]);h.rows[subject]=row
 def enroll(self,scope,relation,subject,stage):
  h=self.heads[scope,relation]
  if stage not in ('fit','qual')or subject in h.fit or subject in h.qual:raise ValueError("enrollment")
  s=self._snapshot(h,subject);info=self._info(h,s)
  if info is None:raise ValueError("incomplete source")
  if stage=='fit':h.fit.add(subject);self._fit_sync(h,subject,s)
  else:h.qual.add(subject)
  h.fingerprints[subject]=self._fingerprint(h,s);self.dep.setdefault((scope,subject),set()).add((scope,relation));h.dirty=True
 def apply(self,e):
  old=self.store.latest.get((e.scope,e.subject));s=self.store.apply(e)
  # Idempotent historical receipt returns old snapshot; never revive.
  if self.store.latest.get((e.scope,e.subject)) is not s or old is s:return s
  for key in self.dep.get((e.scope,e.subject),()):
   h=self.heads[key];fp=self._fingerprint(h,s)
   if fp==h.fingerprints[e.subject]:continue
   if e.subject in h.fit:self._fit_sync(h,e.subject,s)
   h.fingerprints[e.subject]=fp;h.dirty=True
  return s
 def add_atom(self,scope,axis):
  s=self.store.schemas[scope];v=s.add(axis)
  for (ns,rel),h in self.heads.items():
   if ns==scope:
    assert h.basis.add_atom(axis)==v and h.basis.schema.ids==s.ids
    h.dirty=True
  return v
 def requalify(self,scope,relation):
  h=self.heads[scope,relation];vx=[];vy=[];qual=[]
  for subject in sorted(h.qual):
   s=self._snapshot(h,subject);info=self._info(h,s)
   if info is None:continue
   vx.append(info[0]);vy.append(info[1]);qual.append((subject,s.rev,s.event_id,info))
  if len(vx)<32:
   h.dirty=True;return False
  c=CompiledAtoms(h.basis,vx,vy);fit=[]
  for subject,row in sorted(h.rows.items()):
   s=self._snapshot(h,subject);fit.append((subject,s.rev,s.event_id,self._info(h,s)))
  # Qualification must produce an admissible heldout prediction, not merely
  # a nonempty algebraic hypothesis list.
  admitted=int((c.point(vx)>=0).sum())
  h.version+=1;h.compiled=c;h.dirty=admitted<32
  h.digest=hashlib.sha256(json.dumps([scope,relation,h.version,fit,qual,sorted(h.basis.schema.ids.items())],separators=(',',':')).encode()).hexdigest()
  h.receipt_history.append((h.version,h.digest,admitted,len(fit),len(qual)))
  return not h.dirty
 def query(self,scope,subject,relation,closed_schema=False):
  s=self.store.latest.get((scope,subject))
  if s is None or not s.active:return Answer("unknown",None,None)
  ref=(scope,subject,s.rev);y=dict(s.facts).get(relation,UNKNOWN)
  if y==ABSENT:return Answer("observed_absence",None,ref)
  if y>=0:return Answer("observed",y,ref)
  h=self.heads.get((scope,relation))
  if h is None or not h.current() or ABSENT in s.axes or (UNKNOWN in s.axes and not closed_schema):return Answer("unknown",None,ref)
  counts=self.store.schemas[scope].counts
  sets=[(a,)if a>=0 else tuple(range(counts[i]))for i,a in enumerate(s.axes)]
  y=h.compiled.partial(sets)
  if y<0:return Answer("unknown",None,ref)
  return Answer("conditional_known_schema",y,ref,h.model_id,h.digest)

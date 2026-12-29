"""Detached sparse relation evidence index for a witnessed native CA3 row.
No answer token IDs, model writes, actual trace content or autonomous semantics.
Explicit source annotations are not proof that the described relation is true.
"""
from dataclasses import dataclass
from collections import defaultdict
import asyncio,hashlib,inspect,weakref
from pathlib import Path
from pilot_scope import LiteralOccurrence,PilotScope
from reader import ReadLease,Decision

SCOPE_SHA='cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa'
READER_SHA='b2f583fca1f8ee7a9534fdef4378abbb04c83b6eb64e343ddd3c60b899b3ee40'

def req(ok,msg):
 if not ok:raise ValueError(msg)
def task():
 try:return asyncio.current_task()
 except RuntimeError:return None
def name(s):return type(s)is str and 0<len(s.encode('utf-8'))<=256

def label_tuple(x,cap):return type(x)is tuple and 0<len(x)<=cap and all(name(v)for v in x)

@dataclass(frozen=True)
class Schema:
 relation:str
 roles:tuple
 anchor_position:int
 context_axes:tuple
 fixed_positions:tuple
 cardinality:str
 def __post_init__(self):
  req(name(self.relation)and label_tuple(self.roles,8)and len(self.roles)>=2,'relation/ordered role arity')
  req(type(self.anchor_position)is int and 0<=self.anchor_position<len(self.roles),'anchor position')
  req(label_tuple(self.context_axes,8)and len(set(self.context_axes))==len(self.context_axes),'explicit unique context axes')
  req(type(self.fixed_positions)is tuple and tuple(sorted(set(self.fixed_positions)))==self.fixed_positions and all(type(i)is int and 0<=i<len(self.roles)for i in self.fixed_positions)and self.anchor_position in self.fixed_positions,'explicit functional determinant')
  req(self.cardinality in ('functional','multi','unknown'),'explicit cardinality')
  req(self.cardinality!='functional' or len(self.fixed_positions)<len(self.roles),'functional dependent position required')

@dataclass(frozen=True,eq=False)
class Cue:
 """Independent observed source annotations, not query targets. Participant
 positions are ordered and repeated roles remain distinct. All receipts refer
 to the same exact source revision; semantic context/trajectory are supplied.
 """
 schema:Schema
 participants:tuple
 context:tuple
 trajectory:tuple
 def __post_init__(self):
  req(type(self.schema)is Schema and type(self.participants)is tuple and len(self.participants)==len(self.schema.roles),'schema participant arity')
  req(all(type(r)is LiteralOccurrence and r.role==role for r,role in zip(self.participants,self.schema.roles)),'actual typed input roles')
  req(len(set(r.occurrence_id for r in self.participants))==len(self.participants),'no reused occurrence; multiplicity needs distinct spans')
  spans=sorted((r.start,r.end)for r in self.participants)
  req(all(a[1]<=b[0]for a,b in zip(spans,spans[1:])),'distinct nonoverlapping actual literal spans')
  a=self.anchor
  req(all(r.scope==a.scope and r.source_id==a.source_id and r.revision==a.revision and r.raw==a.raw for r in self.participants),'exact common source observation')
  req(type(self.context)is tuple and len(self.context)==len(self.schema.context_axes) and all(name(v)for v in self.context),'explicit context coordinates')
  req(type(self.trajectory)is tuple and len(self.trajectory)<=8 and all(name(v)for v in self.trajectory),'explicit ordered trajectory coordinates')
 @property
 def anchor(self):return self.participants[self.schema.anchor_position]
 @property
 def declaration_key(self):return (self.schema.relation,self.anchor.scope,self.anchor.source_id,self.anchor.revision,tuple(r.occurrence_id for r in self.participants))
 @property
 def fact(self):return (self.schema.relation,self.anchor.scope,self.context,self.trajectory,tuple(r.key for r in self.participants))
 @property
 def slot(self):return (self.schema.relation,self.anchor.scope,self.context,self.trajectory,tuple(self.participants[i].key for i in self.schema.fixed_positions))

@dataclass(frozen=True,eq=False)
class Observation:
 annotation_id:str
 cue:Cue
 status:str
 row:int

@dataclass(frozen=True)
class FactView:
 status:str
 row:int|None
 fact:tuple|None
 positive_sources:tuple=()
 negative_sources:tuple=()
 conflict_sources:tuple=()
 annotation_refs:tuple=()
 native_trace_status:str='UNBOUND_FACT_TRACE'
 execution_permitted:bool=False

class EdgeIndex:
 """Sparse fact/functional-slot index on one disposable actual CA3 scope.
 Source annotations independently declared before query. Native candidate
 receipt must be issued by the current exact ReadLease; this component does
 not assert Flat selected an issued candidate unless caller proves it.
 No arbitrary trace handles; fact-level learned native content is unbound.
 """
 def __init__(self,owner,scope,schemas,cap=512):
  req(type(scope)is PilotScope and type(cap)is int and 1<=cap<=4096,'bounded exact owner scope')
  scope.check(owner)
  req(hashlib.sha256(Path(inspect.getsourcefile(PilotScope)).read_bytes()).hexdigest()==SCOPE_SHA and hashlib.sha256(Path(inspect.getsourcefile(ReadLease)).read_bytes()).hexdigest()==READER_SHA,'exact component source pins')
  req(type(schemas)is tuple and 1<=len(schemas)<=32 and all(type(s)is Schema for s in schemas)and len({s.relation for s in schemas})==len(schemas),'fixed relation schemas')
  self._owner=weakref.ref(owner);self._scope=scope;self._schemas={s.relation:s for s in schemas};self._cap=cap;self._closed=False;self._task=task()
  self._decl={};self._ambiguous=set();self._observed={};self._facts=defaultdict(list);self._slots=defaultdict(list)
 def close(self):self._closed=True
 def _check(self,owner):
  req(not self._closed and self._owner()is owner and self._task is task(),'foreign/expired edge index')
  self._scope.check(owner)
 def _current(self,cue):
  reg=self._scope.registry
  return all(reg._occ.get(r.occurrence_id)is r and reg.current(r)for r in cue.participants)
 def declare(self,owner,cue):
  """Source annotation declaration only. Conflicting metadata for the exact
  same source-participant occurrence assignment invalidates that declaration.
  No hidden role extraction or unobserved context equivalence.
  """
  self._check(owner);req(type(cue)is Cue and cue.schema is self._schemas.get(cue.schema.relation)and self._current(cue),'current declared source/schema')
  k=cue.declaration_key
  if k in self._decl:
   old=self._decl[k]
   if old.fact==cue.fact:return old if k not in self._ambiguous else None
   self._ambiguous.add(k);return None
  req(len(self._decl)<self._cap,'declaration cap');self._decl[k]=cue;return cue
 def _declared(self,cue):
  return type(cue)is Cue and self._decl.get(cue.declaration_key)is cue and cue.declaration_key not in self._ambiguous and self._current(cue)
 def _row(self,owner,cue,lease,decision):
  self._check(owner)
  if not self._declared(cue):return None
  req(type(lease)is ReadLease and lease._scope is self._scope,'foreign native read lease')
  if type(decision)is not Decision or not decision.authority or decision.execution_permitted or decision.receipt is None:return None
  r=decision.receipt;a=cue.anchor
  if r.occurrence_id!=a.occurrence_id or r.key!=a.key or r.input_raw_sha256!=a.raw_sha:return None
  row,_,_=lease.resolve(owner,decision.vector,r)
  return row if row==r.row else None
 def observe(self,owner,cue,lease,decision,annotation_id,status):
  """Bind annotation evidence to genuine native row candidate, not native trace.
  Status positive/negative/unknown is explicit source testimony only.
  """
  req(name(annotation_id)and status in ('positive','negative','unknown'),'typed annotation status and identifier')
  row=self._row(owner,cue,lease,decision)
  if row is None:return False
  prior=self._observed.get(annotation_id)
  if prior is not None:
   req(prior.cue is cue and prior.status==status and prior.row==row,'conflicting annotation replay');return True
  req(len(self._observed)<self._cap,'observation cap')
  o=Observation(annotation_id,cue,status,row);self._observed[annotation_id]=o
  self._facts[(row,cue.fact)].append(o);self._slots[(row,cue.slot)].append(o);return True
 def read(self,owner,cue,lease,decision):
  """Only exact current declared source + current native row yields an edge
  candidate. Return evidence refs, never answer content or row-level trace.
  A different fact under a functional determinant conflicts only when positive
  evidence for both facts exists. Multi and unknown do not imply exclusivity.
  """
  row=self._row(owner,cue,lease,decision)
  if row is None:return FactView('NO_AUTHORITY',None,None)
  obs=[o for o in self._facts.get((row,cue.fact),())if self._declared(o.cue)]
  pos=[o for o in obs if o.status=='positive'];neg=[o for o in obs if o.status=='negative']
  rival=[]
  if cue.schema.cardinality=='functional' and pos:
   rival=[o for o in self._slots.get((row,cue.slot),())if o.cue.fact!=cue.fact and o.status=='positive' and self._declared(o.cue)]
  def sources(v):return tuple(sorted({(o.cue.anchor.source_id,o.cue.anchor.revision)for o in v}))
  status='CONFLICT'if pos and (neg or rival) else 'OBSERVED'if pos else 'REFUTED'if neg else 'UNKNOWN'
  return FactView(status,row,cue.fact,sources(pos),sources(neg),sources(rival),tuple(sorted(o.annotation_id for o in (*obs,*rival))))
 def counts(self):return dict(declarations=len(self._decl),observations=len(self._observed),facts=len(self._facts),functional_slots=len(self._slots),ambiguous_declarations=len(self._ambiguous))

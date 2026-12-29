"""Explicit occurrence-labeled role multiplicity around RFC13 numeric atlas.
Never infer missing slots, reorder by anchor ID, or equate Gram match to identity.
Only fixed, source-provided slot schemas; unknown shape refuses.
"""
from dataclasses import dataclass
from types import MappingProxyType
from hashlib import sha256
import numpy as np
from semantic_atlas import AnchorStore,PairSchema,ReversibleAtlasIndex,observation,fit_atlas
MAX_SLOTS=32

def _id(x):return type(x)is str and 0<len(x)<=256
@dataclass(frozen=True)
class Slot:
 role:str
 occurrence:str
 anchor:str
 def __post_init__(self):
  if not all(_id(x)for x in (self.role,self.occurrence,self.anchor)):raise ValueError('invalid occurrence identity')
@dataclass(frozen=True)
class OccurrenceSchema:
 slots:tuple
 step:float=.025
 def __post_init__(self):
  if type(self.slots)is not tuple or not 2<=len(self.slots)<=MAX_SLOTS or any(type(x)is not tuple or len(x)!=2 or not all(_id(y)for y in x)for x in self.slots)or len(set(self.slots))!=len(self.slots)or len(set(x[1]for x in self.slots))!=len(self.slots):raise ValueError('invalid fixed occurrence schema')
  # Slot ordinal names are scoped by the explicit role+occurrence schema;
  # disjoint roles and repeated anchor IDs do not collapse into one role.
  object.__setattr__(self,'pair_schema',PairSchema(tuple(f'slot-{i}'for i in range(len(self.slots))),self.step))
 def bind(self,event,world,records):
  if not _id(event)or not _id(world):raise ValueError('event/world identity')
  if type(records)is not tuple or len(records)!=len(self.slots)or any(type(x)is not Slot for x in records):raise ValueError('unsupported multiplicity')
  by={(x.role,x.occurrence):x.anchor for x in records}
  if len(by)!=len(records)or set(by)!=set(self.slots):raise ValueError('incomplete/duplicate occurrence slots')
  return OccurrenceBinding(event,world,self.slots,self.pair_schema.roles,tuple(by[x]for x in self.slots))
@dataclass(frozen=True)
class OccurrenceBinding:
 event:str
 world:str
 occurrence_schema:tuple
 schema:tuple
 anchors:tuple

def _validate(schema,store,binding):
 if type(schema)is not OccurrenceSchema or type(store)is not AnchorStore or type(binding)is not OccurrenceBinding or binding.occurrence_schema!=schema.slots or binding.schema!=schema.pair_schema.roles or binding.world!=store.world or not _id(binding.event)or type(binding.anchors)is not tuple or len(binding.anchors)!=len(schema.slots)or any(not _id(a)or a not in store.lookup for a in binding.anchors):raise ValueError('foreign or unsupported occurrence binding')
 # Repeated anchors are explicitly valid here, unlike RFC13 RoleBinding.
 # RFC13 PairSchema numeric encode only requires validated ordered references.
 return binding
@dataclass(frozen=True)
class OccurrenceObservation:
 schema:OccurrenceSchema
 store:AnchorStore
 binding:OccurrenceBinding
 future:tuple
 def numeric(self):return observation(self.schema.pair_schema,self.store,_validate(self.schema,self.store,self.binding),self.future)
@dataclass(frozen=True)
class OccurrenceModel:
 schema:OccurrenceSchema
 fitted:object
 def predict(self,store,binding):
  try:_validate(self.schema,store,binding)
  except ValueError:return dict(status='UNKNOWN',reason='unsupported_occurrence_shape')
  if not self.fitted.model.promoted:return dict(status='UNKNOWN',reason='unqualified_facet_model')
  return dict(status='CONDITIONAL_PREDICTION',value=self.fitted.model.predict(store,binding).tolist(),execution_permitted=False)
 def index(self,store):return OccurrenceIndex(self,store)
class OccurrenceIndex:
 def __init__(self,model,store):self.model=model;self.store=store;self.inner=ReversibleAtlasIndex(model.fitted.model,store)
 def add(self,binding):self.inner.add(_validate(self.model.schema,self.store,binding))
 def remove(self,event):self.inner.remove(event)
 def query(self,binding,max_candidates=256):
  try:_validate(self.model.schema,self.store,binding)
  except ValueError:return dict(status='UNKNOWN',reason='unsupported_occurrence_shape',matches=())
  q=self.inner.exact(binding,max_candidates=max_candidates)
  return dict(status='GEOMETRIC_CANDIDATES'if q.complete else 'INCOMPLETE',matches=q.matches,complete=q.complete,dots=q.dot_products,identity_asserted=False,execution_permitted=False)

def train_occurrence_atlas(schema,role_snapshot,train,selection,calibration,max_facets=6):
 def convert(rows):
  if any(type(x)is not OccurrenceObservation or x.schema!=schema for x in rows):raise ValueError('foreign observation shape')
  return [x.numeric()for x in rows]
 # Pin exact role/occurrence schema in the caller's role_snapshot string;
 # numeric model facets are slot ordinals, not learned linguistic labels.
 if not _id(role_snapshot):raise ValueError('source role snapshot')
 h=sha256()
 for v in (role_snapshot,)+tuple(z for pair in schema.slots for z in pair):
  b=v.encode('utf-8');h.update(len(b).to_bytes(4,'big'));h.update(b)
 fitted=fit_atlas(schema.pair_schema,h.hexdigest(),convert(train),convert(selection),convert(calibration),max_facets=max_facets)
 return OccurrenceModel(schema,fitted)

class OccurrenceCoreAdapter:
 """Fresh actual core source occurrence authority; geometry remains candidate-only.
 Explicit registry maps unique core slot names to source role+occurrence labels.
 No role inference, hidden target or fallback for unobserved variable cardinality.
 """
 def __init__(self,core,scope,store,schema,registry):
  if type(schema)is not OccurrenceSchema or type(store)is not AnchorStore or store.world!=scope or type(registry)is not dict or set(registry)!=set(core.roles)or set(registry.values())!=set(schema.slots):raise ValueError('explicit occurrence registry mismatch')
  try:expected=AnchorStore(scope,{i:core.anchors.code(i)for i in store.ids})
  except (KeyError,ValueError):raise ValueError('unbound canonical anchor store')
  if expected.digest!=store.digest:raise ValueError('canonical anchor bytes mismatch')
  self.core=core;self.scope=scope;self.store=store;self.schema=schema;self.registry=MappingProxyType(dict(registry))
 def binding(self,occurrence):
  if not _id(occurrence):raise ValueError('occurrence identity')
  _,_,_,auth,_=self.core._scope(self.scope);r=auth.get(occurrence)
  if r is None or r[1]!=1:return None,None
  slots=tuple(Slot(*self.registry[role],identity)for role,identity in r[0]);b=self.schema.bind(occurrence,self.scope,slots)
  try:_validate(self.schema,self.store,b)
  except ValueError:return None,None
  return b,r[2]
 def observed_training(self,occurrence,future):
  b,proof=self.binding(occurrence)
  if b is None:raise ValueError('unqualified current source occurrence')
  return OccurrenceObservation(self.schema,self.store,b,future),proof
 def predict(self,model,occurrence):
  b,proof=self.binding(occurrence)
  if b is None:return dict(status='UNKNOWN',reason='unqualified_current_occurrence')
  return dict(**model.predict(self.store,b),source_proof=proof)
 def query(self,index,occurrence,max_candidates=256):
  b,proof=self.binding(occurrence)
  if b is None:return dict(status='UNKNOWN',reason='unqualified_current_occurrence',matches=())
  q=index.query(b,max_candidates=max_candidates)
  if not q.get('complete'):return q
  fresh=[]
  for event in q['matches']:
   current,_=self.binding(event);stored=index.inner._records[event][0]
   if current==stored:fresh.append(event)
  return dict(**{k:v for k,v in q.items()if k!='matches'},matches=tuple(fresh),historical_stale_filtered=len(q['matches'])-len(fresh),coverage='indexed_snapshot_only',current_complete=False,source_proof=proof)

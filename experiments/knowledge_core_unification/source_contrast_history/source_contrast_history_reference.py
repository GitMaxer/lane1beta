"""Detached causal source-history contrast proposal. No target IDs or score input.
Caller must bind actual native scored ONSET read and actual completed writer event.
This reference proves local receipt continuity, not authentication of arbitrary
caller claims, native training, actual update, or source semantics.
"""
from dataclasses import dataclass
import asyncio,hashlib,inspect,math,os,threading,weakref
from pathlib import Path
import torch
from torch.nn import functional as F
from pilot_scope import LiteralOccurrence,Registry
REGISTRY_SHA="cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa"
DIM=516
DOSE=.125
EPS=1e-8
def req(v,m):
 if not v:raise ValueError(m)
def task():
 try:return asyncio.current_task()
 except RuntimeError:return None
def execution():return os.getpid(),threading.get_ident(),task()
def feature_ok(x):
 return isinstance(x,torch.Tensor)and x.dtype==torch.float32 and x.device.type=="cpu"and x.shape==(DIM,)and bool(torch.isfinite(x).all())and float(x.norm())>EPS
def digest(x):return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()
def current(reg,r):
 return type(reg)is Registry and type(r)is LiteralOccurrence and reg._occ.get(r.occurrence_id)is r and reg.current(r)
def pair_current(reg,a,b):
 if not(current(reg,a)and current(reg,b)):return False
 return (a.role in ("giver","receiver")and a.source_class=="person"and b.role=="context"and b.source_class=="place"
   and (a.scope,a.source_id,a.revision,a.raw)==(b.scope,b.source_id,b.revision,b.raw)
   and a.occurrence_id!=b.occurrence_id and (a.end<=b.start or b.end<=a.start))
@dataclass(frozen=True,eq=False)
class ObservedRead:
 event_ref:str
 epoch:int
 registry_epoch:int
 cue:LiteralOccurrence
 context:LiteralOccurrence
 physical_ticks:tuple
 feature:torch.Tensor
 feature_sha256:str
 @property
 def tick(self):return self.physical_ticks[-1]

@dataclass(frozen=True)
class CompletedWriter:
 # Explicit independent actual native writer observer receipt; no targets.
 event_ref:str
 epoch:int
 tick:int
 observed_feature_sha256:str

@dataclass(frozen=True,eq=False)
class ContrastProposal:
 mode:str
 current_event:str
 prior_event:str
 prior_tick:int
 current_tick:int
 direction:torch.Tensor
 dose:float
 authority:bool=False
 execution_permitted:bool=False

class SourceHistory:
 """Disposable source-scoped, bounded actual ONSET history.
 Owner epoch must be bound to the genuine native lifecycle (new epoch on
 restore/reset/owner substitution). Supplied epoch alone cannot detect an
 unreported owner mutation. Any source registry epoch change invalidates scope.
 Distinct actual writer event refs, current source receipt objects and
 physical chronology required. FIFO holds only committed observed read vectors.
 No target ID, score, label, W or synthetic old physiological update.
 """
 def __init__(self,owner,registry,owner_epoch,capacity=32,max_events=4096):
  req(type(registry)is Registry and type(owner_epoch)is int and owner_epoch>=0,"actual scoped registry/owner epoch")
  req(hashlib.sha256(Path(inspect.getsourcefile(LiteralOccurrence)).read_bytes()).hexdigest()==REGISTRY_SHA,"exact literal registry source")
  req(type(capacity)is int and 2<=capacity<=128 and type(max_events)is int and capacity<=max_events<=4096,"bounded history")
  self._owner=weakref.ref(owner);self._execution=execution();self._reg=registry;self._reg_epoch=registry.epoch;self._epoch=owner_epoch
  self.capacity=capacity;self.max_events=max_events;self._history=[];self._seen=set();self._last_tick=-1
  self._pending=None;self._issued=[];self._closed=False;self.last_reason="EMPTY"
 def _check(self,owner,epoch):
  req(not self._closed and self._owner()is owner and self._execution==execution()and type(epoch)is int and epoch==self._epoch and self._reg.epoch==self._reg_epoch,"foreign/stale owner or source epoch")
 def _valid(self,r):
  return type(r)is ObservedRead and r.epoch==self._epoch and r.registry_epoch==self._reg_epoch and pair_current(self._reg,r.cue,r.context)and feature_ok(r.feature)and digest(r.feature)==r.feature_sha256
 def begin(self,owner,epoch,cue,context,feature,physical_ticks,event_ref,*,eventful,position):
  self._check(owner,epoch)
  req(self._pending is None and len(self._seen)<self.max_events,"one pending actual ONSET and event budget")
  req(type(event_ref)is str and 0<len(event_ref)<=256 and event_ref not in self._seen,"distinct native writer event")
  req(type(position)is int and position==0 and type(eventful)is bool and eventful,"actual scored ONSET only")
  req(type(physical_ticks)is tuple and 0<len(physical_ticks)<=64 and all(type(t)is int and t>=0 for t in physical_ticks)and all(b==a+1 for a,b in zip(physical_ticks,physical_ticks[1:]))and physical_ticks[0]>self._last_tick,"actual ordered physical read")
  req(pair_current(self._reg,cue,context)and feature_ok(feature),"current exact source and actual nonzero read")
  x=feature.detach().clone();r=ObservedRead(event_ref,epoch,self._reg_epoch,cue,context,physical_ticks,x,digest(x))
  self._pending=r;self._seen.add(event_ref);self._last_tick=r.tick;self._issued.clear();return r
 def _prior(self,r):
  same=[x for x in self._history if self._valid(x)and x.tick<r.tick and x.cue.key==r.cue.key]
  # An opposite context requires distinct independently observed raw source
  # receipt and context literal; no partner/target, not another role or identity.
  opposite=[x for x in same if x.context.identity!=r.context.identity and x.cue.source_id!=r.cue.source_id and x.cue.raw_sha!=r.cue.raw_sha]
  if not opposite:return None,None
  p=opposite[-1];lag=r.tick-p.tick
  control=[x for x in same if x.context.identity==r.context.identity]
  m=min(control,key=lambda x:(abs((r.tick-x.tick)-lag),-x.tick))if control else None
  return p,m
 def propose(self,owner,epoch,r,mode="contrast"):
  self._check(owner,epoch);req(mode in ("contrast","sham","same_context"),"explicit reference mode")
  if self._pending is not r or not self._valid(r):
   self.last_reason="NO_CURRENT_ACTUAL_READ";return None
  p,m=self._prior(r)
  if p is None:self.last_reason="NO_INDEPENDENT_OPPOSITE_CONTEXT";return None
  if mode=="same_context"and m is None:self.last_reason="NO_MATCHED_SAME_CONTEXT";return None
  u=F.normalize(r.feature.double(),dim=0)
  def tangent(x):
   v=F.normalize(x.feature.double(),dim=0);d=u-v;d=d-torch.dot(d,u)*u
   return F.normalize(d,dim=0)if float(d.norm())>EPS else None
  real=tangent(p)
  if real is None:self.last_reason="DEGENERATE_OPPOSITE";return None
  # Fixed context-independent same-angle tangent, common support gate.
  z=torch.zeros_like(u);z[int(u.abs().argmin())]=1;z=z-torch.dot(z,u)*u
  if float(z.norm())<=EPS:self.last_reason="DEGENERATE_SHAM";return None
  z=F.normalize(z,dim=0)
  if abs(float(torch.dot(z,real)))>=.999:self.last_reason="MATCHED_SHAM_NOT_DISTINCT";return None
  chosen=m if mode=="same_context"else p
  t=tangent(m)if mode=="same_context"else(z if mode=="sham"else real)
  if t is None:self.last_reason="DEGENERATE_SAME_CONTEXT";return None
  direction=t.to(r.feature)
  req(feature_ok(direction)and abs(float(direction.norm())-1)<2e-6 and abs(float(torch.dot(direction.double(),u)))<2e-6,"bounded actual tangent")
  # At most three current choices; duplicate calls return same issued object.
  hit=[x for x in self._issued if x[0].mode==mode]
  if hit:
   q,prior,h=hit[0]
   req(prior is chosen and digest(q.direction)==h,"unchanged issued proposal");return q
  q=ContrastProposal(mode,r.event_ref,chosen.event_ref,chosen.tick,r.tick,direction,DOSE)
  self._issued.append((q,chosen,digest(direction)));self.last_reason="CANDIDATE_ONLY";return q
 def valid(self,owner,epoch,r,p):
  try:self._check(owner,epoch)
  except ValueError:return False
  if self._pending is not r or not self._valid(r):return False
  hit=[x for x in self._issued if x[0]is p]
  if len(hit)!=1:return False
  q,prior,h=hit[0]
  return (any(x is prior for x in self._history)and self._valid(prior)and prior.tick<r.tick
   and q.current_event==r.event_ref and q.prior_event==prior.event_ref and q.current_tick==r.tick and q.prior_tick==prior.tick
   and feature_ok(q.direction)and digest(q.direction)==h and not q.authority and not q.execution_permitted and q.dose==DOSE)
 def commit(self,owner,epoch,r,writer):
  self._check(owner,epoch)
  req(self._pending is r and self._valid(r)and type(writer)is CompletedWriter
   and type(writer.event_ref)is str and type(writer.epoch)is int and type(writer.tick)is int and type(writer.observed_feature_sha256)is str
   and (writer.event_ref,writer.epoch,writer.tick,writer.observed_feature_sha256)==(r.event_ref,epoch,r.tick,r.feature_sha256),"actual completed writer receipt must match current observed read")
  # Actual caller must prove write completion; no target-dependent admission.
  q=ObservedRead(r.event_ref,r.epoch,r.registry_epoch,r.cue,r.context,r.physical_ticks,r.feature.detach().clone(),r.feature_sha256)
  self._history.append(q);self._history=self._history[-self.capacity:];self._pending=None;self._issued.clear()
 def abort(self,owner,epoch,r):
  self._check(owner,epoch);req(self._pending is r,"current actual read")
  self._pending=None;self._issued.clear() # event ref/tick remains spent
 def close(self):
  req(self._execution==execution(),"foreign scope close");self._closed=True;self._pending=None;self._issued.clear();self._history.clear();self._seen.clear()
 def counts(self):return dict(committed=len(self._history),seen=len(self._seen),pending=self._pending is not None,closed=self._closed)

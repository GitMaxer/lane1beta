"""Bounded detached native trace event capture, keyed by witnessed fact/query slot.
No target IDs in address, no external trace lookup, no direct output/logits.
Only exact original native registration's actually observed payload is stored.
"""
from dataclasses import dataclass
import contextlib,hashlib,inspect,weakref
from pathlib import Path
import torch
from edge_index import EdgeIndex,Cue
from reader import ReadLease,Decision,_sha,_bank_digest
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout as Native

EDGE_SHA='3fc38ef4e0339efee13ca0cb77f7aa1da76130b07bdf2f863699c50fcce3b76b'
READOUT_SHA='0ce3bfb9329bd5feabb18dc34f519962e99d7b8c4bcfe74d6d64c27b85a9c519'
_REGISTER=Native.register_episode_trace

def req(ok,msg):
 if not ok:raise ValueError(msg)
def sha_file(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def text_id(x):return type(x)is str and 0<len(x.encode('utf-8'))<=256

def trace_state(owner):return (owner.w_episode_trace,owner.w_episode_trace_len)
def trace_digest(owner):return _sha(list(trace_state(owner)))
def trace_equal(a,b):return all(torch.equal(x,y)and x.dtype==y.dtype and x.shape==y.shape for x,y in zip(trace_state(a),trace_state(b)))

def _reference(owner,global_state=False):
 # Native method reads only row count/max_pos/actual trace tensors. Use a
 # detached instance without constructor or other model state; exact original
 # methods handle validation, row growth, unique/conflict and missing.
 v=object.__new__(Native);v.max_pos=owner.max_pos
 n=int(owner.w_ca3_attractors.shape[0])if global_state else 1
 v.w_ca3_attractors=torch.empty((n,0),dtype=torch.float32)
 if global_state:v.w_episode_trace,v.w_episode_trace_len=(t.detach().clone()for t in trace_state(owner))
 else:v.w_episode_trace=torch.empty((0,v.max_pos),dtype=torch.int32);v.w_episode_trace_len=torch.empty((0,),dtype=torch.int32)
 return v

@dataclass(frozen=True,eq=False)
class TraceEvent:
 event_id:str
 annotation_id:str
 cue:Cue
 row:int
 payload:tuple
 native_status:str
 global_trace_before:str
 global_trace_after:str

class FactTraceBank:
 """One disposable owner + exact existing EdgeIndex. Training caller must
 open capture ONLY at a genuine original source-bound native trace event.
 The component verifies exactly one invocation and current row/evidence; it
 cannot by itself prove caller is the authentic Flat training loop.
 """
 def __init__(self,owner,index,cap=512,total_cells=32768,global_bytes=16*1024**2):
  req(type(owner)is Native and type(index)is EdgeIndex,'exact native readout/index types')
  index._check(owner)
  req(sha_file(inspect.getsourcefile(Native))==READOUT_SHA and sha_file(inspect.getsourcefile(EdgeIndex))==EDGE_SHA and Native.register_episode_trace is _REGISTER,'exact source pins')
  req(type(cap)is int and 1<=cap<=4096 and type(total_cells)is int and 1<=total_cells<=2**20 and type(global_bytes)is int and 1<=global_bytes<=16*1024**2,'bounded trace bank')
  req(type(owner.max_pos)is int and 1<=owner.max_pos<=512,'bounded native positional window')
  self._owner=weakref.ref(owner);self.index=index;self.cap=cap;self.total_cells=total_cells;self.global_bytes=global_bytes
  self._events={};self._facts={};self._cells=0;self.epoch=0;self.active=False;self.closed=False;self.quarantined=False
 def _check(self,owner):
  req(owner is not None and not self.closed and not self.quarantined and self._owner()is owner,'foreign/closed/quarantined fact trace bank')
  self.index._check(owner);req(Native.register_episode_trace is _REGISTER,'native registration class changed')
  ts,ls=trace_state(owner)
  req(ts.device.type==ls.device.type=='cpu' and ts.dtype==ls.dtype==torch.int32 and ts.ndim==2 and ts.shape[1]==owner.max_pos and ls.shape==(ts.shape[0],) and sum(t.numel()*t.element_size()for t in (ts,ls))<=self.global_bytes,'exact bounded native trace storage')
 def close(self):req(not self.active,'active capture');self.closed=True
 def _index_pin(self):
  i=self.index
  return (tuple((k,v.fact)for k,v in i._decl.items()),frozenset(i._ambiguous),tuple((k,o.row,o.cue.declaration_key,o.status)for k,o in i._observed.items()),i._scope.registry.epoch)
 def _annotation(self,cue,annotation_id,row):
  a=self.index._observed.get(annotation_id)
  return a is not None and a.cue is cue and a.row==row and a.status=='positive' and self.index._declared(cue)
 def _qualified(self,owner,cue,lease,decision):
  v=self.index.read(owner,cue,lease,decision)
  return v if v.status=='OBSERVED'and v.row is not None else None
 @contextlib.contextmanager
 def capture(self,owner,cue,lease,decision,annotation_id,event_id):
  """Yield ONE explicit actual native registration callback. Native integration
  must invoke it in place of exact original trace writer, after actual write
  provenance is verified. No direct payload/storage setter exists. Any failure
  restores original *native trace tensors* including object refs; other owner
  state changes are not reversible here and quarantine this disposable bank.
  """
  self._check(owner);req(not self.active,'nested fact trace capture')
  req(text_id(annotation_id)and text_id(event_id)and event_id not in self._events and len(self._events)<self.cap,'bounded new actual native event')
  view=self._qualified(owner,cue,lease,decision);req(view is not None and self._annotation(cue,annotation_id,view.row),'exact current positive fact annotation and native row')
  row=view.row;refs=trace_state(owner);before=tuple(t.detach().clone()for t in refs);before_digest=trace_digest(owner);bank_pin=_bank_digest(owner);index_pin=self._index_pin();captured=None;calls=0
  self.active=True
  def register(actual_row,payload):
   nonlocal calls,captured
   calls+=1;req(calls==1 and type(actual_row)is int and actual_row==row,'single actual expected native trace row')
   req(type(payload)is list and len(payload)<=4096 and all(type(v)is int for v in payload),'actual native represented integer list required')
   # Use exact native validation and represented prefix, not any fact value.
   incoming=tuple(owner._checked_trace_ids(payload[:owner.max_pos]));req(self._cells+len(incoming)<=self.total_cells,'fact trace cell cap')
   req(self._index_pin()==index_pin and _bank_digest(owner)==bank_pin and trace_digest(owner)==before_digest and self._qualified(owner,cue,lease,decision)is not None,'source/owner changed before native call')
   reference=_reference(owner,global_state=True);expected=_REGISTER(reference,row,list(incoming))
   status=_REGISTER(owner,actual_row,payload)
   req(status==expected and trace_equal(owner,reference)and tuple(payload[:owner.max_pos])==incoming,'actual native registration differs from exact detached reference')
   captured=TraceEvent(event_id,annotation_id,cue,row,incoming,status,before_digest,trace_digest(owner));return status
  try:
   yield register
   req(calls==1 and captured is not None,'actual native registration missing')
   self._check(owner);req(self._index_pin()==index_pin and _bank_digest(owner)==bank_pin and trace_digest(owner)==captured.global_trace_after and self._qualified(owner,cue,lease,decision)is not None,'source/owner changed during native call')
   events=dict(self._events);facts=dict(self._facts);events[event_id]=captured;facts[(row,cue.fact)]=(*facts.get((row,cue.fact),()),captured)
   cells=self._cells+len(captured.payload);epoch=self.epoch+1
   self._events,self._facts,self._cells,self.epoch=events,facts,cells,epoch
  except BaseException:
   # Restore only native arrays this pinned method can write. If external
   # caller mutated other bank/index state, do not claim whole-owner rollback.
   try:
    for r,b in zip(refs,before):r.copy_(b)
    owner.w_episode_trace,owner.w_episode_trace_len=refs
    req(trace_digest(owner)==before_digest,'native trace rollback mismatch')
    if _bank_digest(owner)!=bank_pin or self._index_pin()!=index_pin:self.quarantined=True
   except BaseException:self.quarantined=True;raise
   raise
  finally:self.active=False
 def read_scope(self,owner,lease):return FactReadScope(self,owner,lease)
 def counts(self):return dict(events=len(self._events),facts=len(self._facts),cells=self._cells,epoch=self.epoch,quarantined=self.quarantined)

class FactReadScope:
 """Fresh native row lease, global trace pin, fact bank epoch, source/index
 snapshot. No cross-query reuse, no source current fallback to global trace.
 """
 def __init__(self,bank,owner,lease):
  bank._check(owner);req(not bank.active and type(lease)is ReadLease and lease._scope is bank.index._scope,'exact current native read lease')
  lease._check(owner);req(lease._trace_pin==trace_digest(owner),'native trace changed since row lease')
  self.bank=bank;self._owner=weakref.ref(owner);self.lease=lease;self.epoch=bank.epoch;self.index_pin=bank._index_pin();self.trace_pin=trace_digest(owner);self.active=True;self._bound=None
 def __enter__(self):return self
 def __exit__(self,*_):self.close()
 def close(self):self.active=False
 def _check(self,owner):
  b=self.bank;b._check(owner);req(self.active and self._owner()is owner and not b.active and self.epoch==b.epoch and self.index_pin==b._index_pin()and self.trace_pin==trace_digest(owner),'stale/foreign fact read scope')
  self.lease._check(owner)
 def apical_context(self,cue,decision,actual_syntax_query,*,prefix,pos):
  """Native-compatible trace context only. Caller binds actual current syntax
  query AND already committed free prefix, not teacher target or lookahead.
  A mismatch or past captured prefix refuses rather than substituting content.
  """
  owner=self._owner();self._check(owner);b=self.bank
  if self._bound is None:self._bound=(cue,decision)
  else:req(cue is self._bound[0] and decision is self._bound[1],'cross-query fact read scope')
  req(type(prefix)in (tuple,list)and type(pos)is int and 0<=pos<=owner.max_pos and len(prefix)==pos and all(type(x)is int for x in prefix),'actual committed prefix/position')
  def no(reason,row=None,res=0.,status='no_authority'):
   return dict(pole_idx=row,resonance=res,trace=[],trace_status=status,reason=reason,execution_permitted=False)
  v=b._qualified(owner,cue,self.lease,decision)
  if v is None:return no('no_current_qualified_fact')
  row,res,reason=self.lease.resolve_transformed(owner,decision.vector,actual_syntax_query,decision.receipt)
  if row!=v.row:return no(reason)
  current=[e for e in b._facts.get((row,cue.fact),())if b._annotation(e.cue,e.annotation_id,row)]
  if not current:return no('no_actual_fact_native_trace',row,res,'missing')
  ref=_reference(owner)
  for e in current:_REGISTER(ref,0,list(e.payload))
  status=ref.episode_trace_status(0);self._check(owner)
  if status!='unique':return no('current_fact_native_trace_'+status,row,res,status)
  trace=ref.episode_trace(0)
  if pos>=len(trace) or list(prefix)!=trace[:pos]:return no('actual_committed_prefix_mismatch_or_exhausted')
  self._check(owner)
  return dict(pole_idx=row,resonance=res,trace=list(trace),trace_status='unique',reason='current_observed_fact_native_trace',execution_permitted=False)

"""Typed scope extension; inherits exact native scoped writer transaction."""
import weakref
from pathlib import Path
import scoped_writer as original
from scoped_writer import sha,req,LiteralOccurrence,Registry,PilotScope,capture_bank,AdmissionAbstention,pilot_scope,rp,PILOT_SHA,PANEL_SHA
import event_row_source as fs
from event_row_scope import EventScope
class ScopedWriter(original.ScopedWriter):
 def __init__(self,core,events,binding,opposite=False,capacity=128):
  req(sha(Path(pilot_scope.__file__).read_bytes())==PILOT_SHA and sha(Path(rp.__file__).read_bytes())==PANEL_SHA,"unreviewed source adapter")
  self.core=weakref.ref(core);self.ro=core.dendritic_plateau_readout
  req(int(self.ro.w_ca3_attractors.shape[0])==0,"fresh empty witnessed bank only")
  self.events={e.source_id:e for e in events};req(len(self.events)==len(events),"distinct source records")
  self.prompt_events={e.prompt:e for e in events};req(len(self.prompt_events)==len(events),"distinct exact source bytes")
  self.registry=Registry();self.receipts={}
  for e in events:
   for o in e.occurrences:
    r=fs.receipt(e,o,LiteralOccurrence)
    if r is not None:self.registry.add(r);self.receipts[(e.source_id,o)]=r
  self.context_receipts={}
  for e in events:
   r=fs.context_receipt(e,LiteralOccurrence)
   if r is not None:self.registry.add(r);self.context_receipts[e.source_id]=r
  self.scope=EventScope(self.ro,self.registry,self.context_receipts,binding,capacity=capacity)
  self.rows=();self.opposite=opposite;self.closed=False;self.current_event=None;self.current_receipt=None;self.actual_sources=[];self.writer_active=False
  self.initial_bank=capture_bank(self.ro).digest()
 def begin_source(self,core,prompt,prompt_ids,byte_decoder,train=False):
  self._check(core);event=self.prompt_events.get(prompt)
  if event is None:self.current_event=None;self.current_receipt=None;return None,None
  spans=rp.span_token_ids(core,event,prompt_ids,byte_decoder)
  occ=event.selected(opposite=self.opposite)
  receipt=self.receipts.get((event.source_id,occ))if occ is not None else None
  if receipt is not None:
   req(receipt.raw==prompt.encode("utf-8"),"actual source bytes changed")
   if not self.scope.current_event(receipt):
    if train:raise AdmissionAbstention("actual training source no longer current")
    receipt=None # Actual free read explicitly has no current authority.
  self.current_event=event;self.current_receipt=receipt
  if train:
   req(self.writer_active and event.split=="train"and receipt is not None,"unsupported actual training source")
   self.actual_sources.append((event.source_id,receipt,tuple(prompt_ids),tuple((o.role,tuple(i))for o,i in spans.items())))
  return event,receipt

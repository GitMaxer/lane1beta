"""Explicit location source geometry on actual native token-Mesh transport."""
import inspect,dataclasses,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
import role_source_panel as rp
import role_support_candidate as sc
import stable_scoped_query as sq
import event_source as es
import event_writer as ew
from transport import ContextTransport as Original,require,sha_file,FLAT_SHA,valid,digest
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
class EventContextTransport(Original):
 def __init__(self,controller,mode,emit):
  require(mode in ('off','context','swapped'),'mode')
  require(type(controller)is sq.QueryController and type(controller.writer)is ew.ScopedWriter,'exact event source scope')
  require(all(sha_file(path)==pin for path,pin in ((es.__file__,"6fbb959c402cbebd9a7d0c3ce86ac6154b81a6cbcc3e800475898f53792096b9"),(ew.__file__,"4be5a2ffb6b4e8c6e28dbd5f6f2dced4441442cd97c759bf93fde1b526be37b5"))),"exact event source candidate")
  self.experimental_mode=mode
  super().__init__(controller,'off'if mode=='off'else'context',emit)
 def _both(self):
  both=super()._both();c=self.controller
  if both is None or type(c.event)is not es.EventSource:return None
  rec=c.writer.context_receipts.get(c.event.source_id);o=c.event.context
  if rec is None or not c.writer.registry.current(rec)or rec.raw!=c.event.raw or (rec.start,rec.end,rec.identity)!=(o.start,o.end,o.literal):return None
  return (*both,rec)
 def _capture(self,q,decision):
  c=self.controller;both=self._both()
  if not decision.authority or decision.receipt is None or both is None:return
  require(len(self.captures)<32,'context capture budget')
  # Current source q and actual two-name role witnesses derived normally.
  _,g=sc.address(self.core,c.event,c.prompt_ids,q,_GPT2_BYTE_DECODER,c.receipt,c.writer.registry,sham=False)
  event=c.event;role=rp.ROLES.index(event.requested_role)
  m=rp.span_token_ids(self.core,dataclasses.replace(event,occurrences=event.occurrences+(event.context,)),c.prompt_ids,_GPT2_BYTE_DECODER)
  ids=m[event.context];used=ids;literal=event.context.literal
  if self.experimental_mode=='swapped':
   # Deliberate fixed context exchange control, never a forged witness.
   alt=es.PLACES[1-es.PLACES.index(literal)];used=tuple(self.core.encode_text(alt))
  else:alt=literal
  basis=torch.from_numpy(rp.role_projection()).to(q)
  v=F.normalize(torch.stack([self.core.get_vec64(t).to(q)for t in used]).sum(dim=0),dim=0);location=F.normalize(basis[:,48:].T@v,dim=0)
  r=torch.zeros_like(q);r[24*(1-role):24*(2-role)]=F.normalize(g['residual'][24*(1-role):24*(2-role)],dim=0);r[48:]=location;r=F.normalize(r,dim=0)
  require(valid(r),'actual contextual event direction')
  self.captures.append((decision,both,r.detach().clone()))
  self.emit(dict(stage='event_context_capture',mode=self.experimental_mode,source=event.source_id,observed_literal=literal,transport_literal=alt,actual_context_ids=list(ids),transport_ids=list(used),current_context_receipt=both[-1].occurrence_id,raw_sha256=both[-1].raw_sha,selected_row=decision.receipt.row,residual=digest(r),authority_created=False,execution_permitted=False))

#!/usr/bin/env python3
"""Experimental disposable-owner CA3 writer orchestration for source-witness pilot.
No default/native repository modifications. Caller explicitly owns fail-stop owner lifecycle.
"""
import contextlib,functools,hashlib,inspect,weakref
from pathlib import Path
import numpy as np
import torch
from pilot_scope import LiteralOccurrence,Registry,PilotScope,capture_bank
import pilot_scope
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.organism.trainer_handoff import data_sha256
import role_source_panel as rp
PILOT_SHA="cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa"
PANEL_SHA="500ceb76242312c5dfd5558abe04a7ac5323f3b7307b3a87f46948cdc90a4cdd"
FIELDS=("w_ca3_attractors","w_ca3_sdr","w_ca3_salience","sdr_column_usage")
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
class AdmissionAbstention(RuntimeError):pass
@contextlib.contextmanager
def hook(obj,name,value):
 had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,value)
 try:yield
 finally:
  if had:setattr(obj,name,old)
  else:delattr(obj,name)
class ScopedWriter:
 def __init__(self,core,events,opposite=False,capacity=128):
  req(sha(Path(pilot_scope.__file__).read_bytes())==PILOT_SHA and sha(Path(rp.__file__).read_bytes())==PANEL_SHA,"unreviewed source adapter")
  self.core=weakref.ref(core);self.ro=core.dendritic_plateau_readout
  req(int(self.ro.w_ca3_attractors.shape[0])==0,"fresh empty witnessed bank only")
  self.events={e.source_id:e for e in events};req(len(self.events)==len(events),"distinct source records")
  self.prompt_events={e.prompt:e for e in events};req(len(self.prompt_events)==len(events),"distinct exact source bytes")
  self.registry=Registry();self.receipts={}
  for e in events:
   for o in e.occurrences:
    r=rp.receipt(e,o,LiteralOccurrence);self.registry.add(r);self.receipts[(e.source_id,o)]=r
  self.scope=PilotScope(self.ro,self.registry,capacity=capacity)
  self.rows=();self.opposite=opposite;self.closed=False;self.current_event=None;self.current_receipt=None;self.actual_sources=[];self.writer_active=False
  self.initial_bank=capture_bank(self.ro).digest()
 def _check(self,core):
  req(not self.closed and self.core()is core and core.dendritic_plateau_readout is self.ro,"foreign/expired disposable core")
  self.scope.check(self.ro)
  req(len(self.rows)==int(self.ro.w_ca3_attractors.shape[0]),"native row/sidecar ownership mismatch")
 def close(self):
  self.current_event=None;self.current_receipt=None;self.scope.close();self.closed=True
 def begin_source(self,core,prompt,prompt_ids,byte_decoder,train=False):
  self._check(core);event=self.prompt_events.get(prompt)
  if event is None:self.current_event=None;self.current_receipt=None;return None,None
  spans=rp.span_token_ids(core,event,prompt_ids,byte_decoder)
  occ=event.selected(opposite=self.opposite)
  receipt=self.receipts[(event.source_id,occ)]if occ is not None else None
  if receipt is not None:
   req(receipt.raw==prompt.encode("utf-8"),"actual source bytes changed")
   if not self.registry.current(receipt):
    if train:raise AdmissionAbstention("actual training source no longer current")
    receipt=None # Actual free read explicitly has no current authority.
  self.current_event=event;self.current_receipt=receipt
  if train:
   req(self.writer_active and event.split=="train"and receipt is not None,"unsupported actual training source")
   self.actual_sources.append((event.source_id,receipt,tuple(prompt_ids),tuple((o.role,tuple(i))for o,i in spans.items())))
  return event,receipt
 def _digest_rows(self):
  return sha(b"".join(r.receipt.occurrence_id.encode()+b"\0"+r.query.tobytes()for r in self.rows))
 @contextlib.contextmanager
 def batch_scope(self,core,scheduled_source_ids,emit):
  self._check(core);req(not self.writer_active and all(k in self.events and self.events[k].split=="train"for k in scheduled_source_ids),"invalid scoped train schedule")
  self.writer_active=True;self.actual_sources=[];writes=[];traces=[]
  old_native=ReadoutBanks._imprint_ca3_pole;old_trace=self.ro.register_episode_trace
  req(old_native is pilot_scope._NATIVE_IMPRINT,"native imprint already wrapped")
  def writer(readout,query,stimulus_ids,response_content_ids,f_mod):
   self._check(core);i=len(writes)
   req(readout is self.ro and i<len(scheduled_source_ids)and len(self.actual_sources)==len(scheduled_source_ids),"foreign or unsealed native batch")
   sid,receipt,input_ids,span_ids=self.actual_sources[i]
   req(sid==scheduled_source_ids[i] and self.registry.current(receipt),"actual source write join")
   selected_span=dict(span_ids)[receipt.role]
   req(all(t in stimulus_ids for t in selected_span)and all(t in input_ids for t in stimulus_ids),"native training source span absent from actual stimulus IDs")
   # Admission is decided using ONLY current observed source receipt + ACTUAL
   # native memory query; teacher response IDs are not inspected until after choice.
   q=query.detach().cpu().contiguous().numpy().copy();decision,row=self.scope.choose(self.ro,self.rows,receipt,q)
   if decision=="REFUSE":
    emit(dict(stage="scoped_write_abstain",source=sid,reason="unqualified witness admission",receipt=receipt.occurrence_id));raise AdmissionAbstention("scoped source write refused before teacher target inspection")
   bank=capture_bank(self.ro);before=bank.digest();side_before=self._digest_rows();old_rows=self.rows
   stage=self.scope.stage(self.ro,bank,old_rows,receipt,q,stimulus_ids,response_content_ids,f_mod)
   if stage is None:raise AdmissionAbstention("native staged arithmetic abstained")
   req(stage.status==decision and stage.row==row and stage.prior_digest==before and stage.execution_permitted is False,"source-only stage decision mismatch")
   self.scope.validate_stage(self.ro,capture_bank(self.ro),old_rows,stage)
   # Disposable owner only. Exact validated four-tensor stage commit, no other
   # owner state writes here. On any commit/trace/owner failure the caller discards
   # the entire fresh owner and never continues partial learning or publishes it.
   old={k:getattr(self.ro,k)for k in FIELDS}
   try:
    for k in FIELDS:setattr(self.ro,k,getattr(stage.bank,k).detach().clone())
    self.rows=stage.rows
    req(capture_bank(self.ro).digest()==stage.result_digest and len(self.rows)==int(self.ro.w_ca3_attractors.shape[0]),"actual staged native bank commit mismatch")
   except BaseException:
    for k,v in old.items():setattr(self.ro,k,v)
    self.rows=old_rows
    raise
   rec=dict(stage="scoped_ca3_write",index=i,source=sid,receipt=receipt.occurrence_id,key=receipt.key,input_raw_sha=receipt.raw_sha,span_ids=span_ids,source_ids=input_ids,admission=decision,row=row,bank_before=before,bank_after=stage.result_digest,side_before=side_before,side_after=self._digest_rows(),input_stimulus_ids=list(stimulus_ids),training_response_content_ids=list(response_content_ids),q_sha=data_sha256(query),registry_epoch=stage.epoch)
   writes.append(rec);emit(rec);return row
  def trace(row,token_ids):
   self._check(core);i=len(traces)
   req(i<len(writes)and writes[i]["row"]==row,"actual explicit native trace row mismatch")
   status=old_trace(row,token_ids)
   rec=dict(stage="scoped_native_trace",index=i,source=writes[i]["source"],row=row,status=status,actual_training_target_ids=list(token_ids))
   traces.append(rec);emit(rec);return status
  try:
   with hook(ReadoutBanks,"_imprint_ca3_pole",staticmethod(functools.wraps(old_native)(writer))),hook(self.ro,"register_episode_trace",functools.wraps(old_trace)(trace)):
    yield
   req(len(self.actual_sources)==len(writes)==len(traces)==len(scheduled_source_ids),"complete actual witnessed train batch")
  finally:
   self.writer_active=False;self.actual_sources=[];self.current_event=None;self.current_receipt=None
  self._check(core)
  emit(dict(stage="scoped_wave_summary",rows=len(self.rows),bank_digest=capture_bank(self.ro).digest(),sidecar_digest=self._digest_rows(),writes=len(writes),traces=len(traces),registry_epoch=self.registry.epoch))

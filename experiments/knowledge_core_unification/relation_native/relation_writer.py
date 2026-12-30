"""Experimental relation writer; disposable owner only. Exact native four-tensor
staging + exactly one real native register call per actual source-bound lesson.
No teacher/response IDs used to choose source row, context slot or query geometry.
"""
import contextlib,functools,hashlib,weakref,inspect
from pathlib import Path
import numpy as np
import torch
import panel as rp
import relational_fact_proposal as lp
import scoped_writer as sw
from pilot_scope import LiteralOccurrence,Registry,PilotScope,capture_bank
import pilot_scope
from reader import ReadLease
from edge_index import EdgeIndex,Schema,Cue
from trace_bank import FactTraceBank
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
PINS={rp:"8641267dd15b7b846b5bd8e813f33a40bfcc3d39c49272d5281f36d8578c0988",lp:"93b2a5d20a6b7cdb1ab20f32d176bec59403c6286def39618bb8555b52017848",sw:"9a87c74ac8445f554800cb38b07c69cd31f9ceace853d3f728ad7fb3fc5edc5b",pilot_scope:"cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa"}
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def receipt(raw,sid,rev,span,sc):
 return LiteralOccurrence(rp.SCOPE,sid,rev,sid+":"+span.role+":"+str(span.start),raw,span.start,span.end,span.role,sc,span.literal)
def registries(events,facts):
 """Independent source facts only; no TeacherLedger or response inventory."""
 qr=Registry();fr=Registry();sources={}
 for e in events:
  if e.source_status!="witnessed"or e.operation!="partner":continue
  c=rp.cue_receipt(e,LiteralOccurrence);x=receipt(e.raw,e.source_id,e.revision,e.context,"place");qr.add(c);qr.add(x);sources[e.source_id]=(c,x)
 f=lp.FactSlotRegistry(fr)
 for x in facts:
  x.validate();a=receipt(x.raw,x.source_id,0,x.giver,"person");b=receipt(x.raw,x.source_id,0,x.receiver,"person");c=receipt(x.raw,x.source_id,0,x.context,"place")
  for r in(a,b,c):fr.add(r)
  f.observe(lp.FactObservation("obs:"+x.source_id,x.group,a,b,c))
 return qr,f,sources

class RelationWriter(sw.ScopedWriter):
 def __init__(self,core,events,facts):
  req(all(sha(Path(m.__file__).read_bytes())==h for m,h in PINS.items()),"exact relation sources")
  self.core=weakref.ref(core);self.ro=core.dendritic_plateau_readout
  req(int(self.ro.w_ca3_attractors.shape[0])==0,"fresh empty relation bank")
  self.events={e.source_id:e for e in events};self.prompt_events={e.prompt:e for e in events}
  req(len(self.events)==len(self.prompt_events)==len(events),"distinct exact source records")
  self.registry,self.fact_registry,self.receipts=registries(events,facts)
  self.scope=PilotScope(self.ro,self.registry,capacity=128);self.rows=();self.opposite=False;self.closed=False;self.current_event=None;self.current_receipt=None;self.actual_sources=[];self.writer_active=False
  self.initial_bank=capture_bank(self.ro).digest()
  self.schemas={r:Schema("request_receiver"if r=="giver"else"request_giver",(r,"context"),0,("operation","context"),(0,1),"unknown")for r in rp.ROLES}
  self.index=EdgeIndex(self.ro,self.scope,tuple(self.schemas.values()),cap=512)
  self.fact_bank=FactTraceBank(self.ro,self.index,cap=512,total_cells=32768)
  self.cues={}
  for k,(a,b)in self.receipts.items():
   e=self.events[k];cue=Cue(self.schemas[a.role],(a,b),(e.operation,b.identity),())
   self.cues[k]=self.index.declare(self.ro,cue);req(self.cues[k]is cue,"current exact query declaration")
 def close(self):
  self.fact_bank.close();self.index.close();self.fact_registry.close();super().close()
 def begin_source(self,core,prompt,prompt_ids,byte_decoder,train=False):
  self._check(core);event=self.prompt_events.get(prompt)
  if event is None:self.current_event=None;self.current_receipt=None;return None,None,None
  a,b=self.receipts.get(event.source_id,(None,None))
  if a is not None and not (self.registry.current(a)and self.registry.current(b)):a=None;b=None
  self.current_event=event;self.current_receipt=a
  if train:
   req(self.writer_active and event.split=="train"and a is not None and b is not None,"unsupported actual training source")
   s=lp.SourceScope(core,event,a,b,self.registry,self.fact_registry,prompt_ids,byte_decoder,self.events)
   try:
    req(s._source_valid and s._spans is not None,"actual current training BPE source")
    cue_ids=s._spans[a.role]
    req(sum(s.ids[i:i+len(cue_ids)]==cue_ids for i in range(len(s.ids)-len(cue_ids)+1))==1,"unique aligned actual cue BPE occurrence")
    self.actual_sources.append((event.source_id,a,b,tuple(prompt_ids),tuple(cue_ids)))
   finally:s.close()
  return event,a,b
 def qualify_fact(self,sid):
  e=self.events[sid];a,b=self.receipts.get(sid,(None,None))
  if a is None:return "NO_SOURCE",None
  return self.fact_registry.qualify(self.registry,a,b,e.operation)
 def current_fact(self,sid,p):
  e=self.events[sid];a,b=self.receipts.get(sid,(None,None))
  return a is not None and self.fact_registry.current(p,self.registry,a,b,e.operation)
 @contextlib.contextmanager
 def batch_scope(self,core,scheduled_source_ids,emit):
  self._check(core);req(not self.writer_active and all(k in self.events and self.events[k].split=="train"for k in scheduled_source_ids),"invalid scoped train schedule")
  self.writer_active=True;self.actual_sources=[];writes=[];traces=[];actual_writes=[]
  old_native=ReadoutBanks._imprint_ca3_pole;old_trace=self.ro.register_episode_trace
  req(old_native is pilot_scope._NATIVE_IMPRINT,"native imprint already wrapped")
  def writer(readout,query,stimulus_ids,response_content_ids,f_mod):
   self._check(core);i=len(writes)
   req(readout is self.ro and i<len(scheduled_source_ids)and len(self.actual_sources)==len(scheduled_source_ids),"foreign or unsealed native batch")
   sid,cue,context,input_ids,cue_ids=self.actual_sources[i]
   req(sid==scheduled_source_ids[i] and self.registry.current(cue)and self.registry.current(context),"actual source write join")
   req(any(tuple(stimulus_ids)[j:j+len(cue_ids)]==cue_ids for j in range(len(stimulus_ids)-len(cue_ids)+1))and all(t in input_ids for t in stimulus_ids),"native training cue span absent")
   # Actual native query and source-only witness are settled before response
   # content IDs are passed to original native arithmetic.
   q=query.detach().cpu().contiguous().numpy().copy();decision,row=self.scope.choose(self.ro,self.rows,cue,q)
   if decision=="REFUSE":raise sw.AdmissionAbstention("scoped relation source write refused")
   bank=capture_bank(self.ro);before=bank.digest();side_before=self._digest_rows();old_rows=self.rows
   stage=self.scope.stage(self.ro,bank,old_rows,cue,q,stimulus_ids,response_content_ids,f_mod)
   req(stage is not None and stage.status==decision and stage.row==row and stage.prior_digest==before and not stage.execution_permitted,"actual source-only bank stage")
   self.scope.validate_stage(self.ro,capture_bank(self.ro),old_rows,stage)
   old={k:getattr(self.ro,k)for k in sw.FIELDS}
   try:
    for k in sw.FIELDS:setattr(self.ro,k,getattr(stage.bank,k).detach().clone())
    self.rows=stage.rows
    req(capture_bank(self.ro).digest()==stage.result_digest and len(self.rows)==int(self.ro.w_ca3_attractors.shape[0]),"actual native bank commit")
   except BaseException:
    for k,v in old.items():setattr(self.ro,k,v)
    self.rows=old_rows
    raise
   rec=dict(stage="relation_ca3_write",index=i,source=sid,receipt=cue.occurrence_id,key=cue.key,context=context.identity,operation=self.events[sid].operation,input_raw_sha=cue.raw_sha,source_ids=input_ids,cue_ids=cue_ids,admission=decision,row=row,bank_before=before,bank_after=stage.result_digest,side_before=side_before,side_after=self._digest_rows(),input_stimulus_ids=list(stimulus_ids),training_response_content_ids=list(response_content_ids),q_sha=data_sha256(query),registry_epoch=stage.epoch)
   writes.append(rec);actual_writes.append((query.detach().clone(),tuple(stimulus_ids),stage.result_digest));emit(rec);return row
  def trace(row,token_ids):
   self._check(core);i=len(traces)
   req(i<len(writes)and writes[i]["row"]==row,"actual explicit native trace row mismatch")
   w=writes[i];sid=w["source"];q,stimulus_ids,pin=actual_writes[i];cue,context=self.receipts[sid];e=self.events[sid]
   req(capture_bank(self.ro).digest()==pin and data_sha256(q)==w["q_sha"],"actual committed native bank/query pin")
   # IMPORTANT: all original actual query read leases closed before batch.
   # Fresh post-write native detached support proof on exact already committed
   # row, same actual source receipt + ACTUAL writer q/SDR, not query-time
   # physiology or global reverse lookup. Captures exactly original native trace.
   fact_status,permit=self.qualify_fact(sid)
   req(permit is not None and self.current_fact(sid,permit),"independent current fact slot required for actual train capture")
   try:
    with ReadLease(self.ro,self.scope,self.rows)as lease:
     sdr=self.ro._compute_cortical_sdr2048(list(stimulus_ids),normalize=False)
     d=lease.cleanup(self.ro,e.prompt,cue,q,sdr)
     req(d.authority and d.receipt is not None and d.receipt.row==row,"postwrite native source proof disagrees with actual row")
     ann="train:"+sid;event_id="actual:"+str(self.fact_bank.epoch)+":"+sid
     req(self.index.observe(self.ro,self.cues[sid],lease,d,ann,"positive") and self.current_fact(sid,permit),"current actual native row fact annotation")
     with self.fact_bank.capture(self.ro,self.cues[sid],lease,d,ann,event_id)as register:
      req(self.current_fact(sid,permit),"fact permit changed before actual native register")
      status=register(row,token_ids)
      req(self.current_fact(sid,permit),"fact permit changed during actual native register")
     req(self.current_fact(sid,permit),"fact permit changed after capture")
     # class native register was invoked once by capture; do not call old_trace.
     rec=dict(stage="relation_native_trace",index=i,source=sid,row=row,context=context.identity,operation=e.operation,status=status,actual_training_target_ids=list(token_ids),postwrite_source_score=d.receipt.score,fact_status=fact_status,event_id=event_id,annotation_id=ann,bank_counts=self.fact_bank.counts())
     traces.append(rec);emit(rec);return status
   finally:self.fact_registry.release(permit)
  try:
   with sw.hook(ReadoutBanks,"_imprint_ca3_pole",staticmethod(functools.wraps(old_native)(writer))),sw.hook(self.ro,"register_episode_trace",functools.wraps(old_trace)(trace)):
    yield
   req(len(self.actual_sources)==len(writes)==len(traces)==len(scheduled_source_ids),"complete actual witnessed train batch")
  finally:
   self.writer_active=False;self.actual_sources=[];self.current_event=None;self.current_receipt=None
  self._check(core)
  emit(dict(stage="relation_wave_summary",rows=len(self.rows),bank_digest=capture_bank(self.ro).digest(),sidecar_digest=self._digest_rows(),writes=len(writes),traces=len(traces),registry_epoch=self.registry.epoch,fact_counts=self.fact_bank.counts()))

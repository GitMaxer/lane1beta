#!/usr/bin/env python3
"""Process-scoped native CA3 query + explicit-row apical adapter, disposable owner only."""
import contextlib,functools,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
import reader
from reader import ReadLease,Decision
from ziwago.cognition.language.parts.readout_math import ReadoutMath
import role_source_panel as rp
import role_support_candidate as sc
import scoped_writer as sw
from scoped_writer import hook
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
SUPPORT_SHA="84e4120cf75a364f5ee87c39d43919bcf5ff294e737fa779ad1250d8d91300d7"
READER_SHA="b2f583fca1f8ee7a9534fdef4378abbb04c83b6eb64e343ddd3c60b899b3ee40"
MODES=("stock","stable_role","role_neutral")
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def selected_decision(p,decisions):
 # Native compute_clause_attractor_poles carries the exact selected tensor
 # object into telemetry. A copied or byte-identical unissued fallback is not
 # a source receipt; never reverse by value or cosine.
 issued=[d for d in decisions if d.receipt is not None and p is d.vector]
 return issued[0]if len(issued)==1 else None
class QueryController:
 def __init__(self,core,writer,mode,emit):
  req(mode in MODES[1:]and isinstance(writer,sw.ScopedWriter),"explicit scoped query mode")
  req(sha(Path(reader.__file__).read_bytes())==READER_SHA,"unreviewed scoped reader")
  req(sha(Path(sc.__file__).read_bytes())==SUPPORT_SHA,"unreviewed bounded role support source")
  req(sha(Path(sw.__file__).read_bytes())=="9a87c74ac8445f554800cb38b07c69cd31f9ceace853d3f728ad7fb3fc5edc5b","unreviewed scoped writer")
  self.core=core;self.writer=writer;self.ro=writer.ro;self.mode=mode;self.emit=emit;self.lease=None;self.event=None;self.receipt=None;self.prompt_ids=None;self.decisions=[];self.selected=None
  req(writer.opposite==(False),"actual source control mismatch")
 def end_query(self):
  if self.lease is not None:self.lease.close()
  self.lease=None;self.event=None;self.receipt=None;self.prompt_ids=None;self.decisions=[];self.selected=None
  self.writer.current_event=None;self.writer.current_receipt=None
 def begin(self,prompt,train):
  self.end_query();self.writer._check(self.core)
  self.prompt_ids=tuple(self.core.encode_text(prompt))
  self.event,self.receipt=self.writer.begin_source(self.core,prompt,self.prompt_ids,_GPT2_BYTE_DECODER,train=train)
  self.lease=ReadLease(self.ro,self.writer.scope,self.writer.rows)
  self.emit(dict(stage="scoped_query_begin",mode=self.mode,source=self.event.source_id if self.event else None,role=self.event.requested_role if self.event else None,receipt=self.receipt.occurrence_id if self.receipt else None,key=self.receipt.key if self.receipt else None,actual_source_ids=list(self.prompt_ids),rows=len(self.writer.rows),train=train))
 def cleanup(self,q,q_sdr2048=None,beta=18.,recent_poles=None):
  req(self.lease is not None,"no current actual source lease")
  self.writer._check(self.core)
  req(isinstance(q,torch.Tensor)and q.dtype==torch.float32 and q.device.type=="cpu"and q.shape==(64,)and bool(torch.isfinite(q).all())and float(q.norm())>0,"actual scoped input query")
  if q_sdr2048 is not None:req(isinstance(q_sdr2048,torch.Tensor)and q_sdr2048.dtype==torch.float32 and q_sdr2048.shape==(2048,)and bool(torch.isfinite(q_sdr2048).all()),"actual scoped SDR")
  raw=q;geometry=None;support_check=None
  # No source transformation before independently current correct-role witness.
  if self.receipt is not None and (self.writer.writer_active or self.writer.scope.eligible_rows(self.ro,self.writer.rows,self.receipt)):
   req(self.event is not None and self.event.selected() is not None,"source role operation")
   q,report=sc.address(self.core,self.event,self.prompt_ids,raw,_GPT2_BYTE_DECODER,self.receipt,self.writer.registry,sham=self.mode=="role_neutral")
   geometry=dict(source_ids=list(report["source_ids"]),span_ids={k:list(v)for k,v in report["span_ids"].items()},role=report["role"],angle=report["angle"],anchor=data_sha256(report["anchor"]),context_residual=data_sha256(report["residual"]),raw_q=data_sha256(raw),mixed_q=data_sha256(q),actual_anchor_cosine=float((report["anchor"]*q).sum()))
  if self.receipt is None:
   # Active scoped owner must never call reader's STOCK_NO_WITNESS path.
   # The raw normalized sensory fallback has no eligible learned row.
   self.lease._check(self.ro)
   d=Decision("NO_AUTHORITY",F.normalize(q.detach(),dim=0).clone(),(),dict(row=None,resonance=0.,salience=1.,no_match=True,consolidated_boost=False),reason="no_current_observed_source_role")
  else:
   d=self.lease.cleanup(self.ro,self.event.prompt,self.receipt,q,q_sdr2048,recent_poles=recent_poles)
   eligible=self.writer.scope.eligible_rows(self.ro,self.writer.rows,self.receipt)
   if eligible and not recent_poles:
    # Independent detached exact native support read, not authority or an
    # input to it. Native cleanup may censor scores below its .12 cutoff.
    view=reader._View(self.ro,eligible)
    _,info=ReadoutMath.clean_up_stimulus_in_ca3_attractor(view,q,q_sdr2048)
    support_check=dict(eligible=list(eligible),native_candidate_top=float(info[0][0])if info else None,native_internal_censored=not bool(info),native_primary_threshold=reader.MIN_PRIMARY)
    if d.authority:req(info and round(info[0][0],4)==d.telemetry["resonance"],"independent native support score mismatch")
    self.lease._check(self.ro)
   req(d.status!="STOCK_NO_WITNESS"and d.execution_permitted is False,"unexpected unscoped authority")
  t=d.telemetry
  self.ro.last_top_pole_idx=-1 if t["row"]is None else t["row"]
  self.ro.last_top_pole_resonance=t["resonance"];self.ro.last_top_pole_salience=t["salience"]
  self.ro.last_ca3_no_match=t["no_match"];self.ro.last_consolidated_boost_applied=t["consolidated_boost"]
  self.decisions.append(d)
  self.emit(dict(stage="scoped_cleanup",mode=self.mode,source=self.event.source_id if self.event else None,status=d.status,reason=d.reason,row=d.receipt.row if d.receipt else None,authority=d.authority,actual_q_sha=data_sha256(q),actual_sdr_sha=data_sha256(q_sdr2048)if q_sdr2048 is not None else None,selected_sha=data_sha256(d.vector),geometry=geometry,recent_count=len(recent_poles)if recent_poles else 0,actual_resonance=t["resonance"],support_check=support_check))
  return d.vector,list(d.candidates)
 def telemetry(self,poles,resonances):
  req(self.lease is not None and len(poles)==1 and len(resonances)==1,"single actual native pole route required")
  p=poles[0];self.selected=selected_decision(p,self.decisions)
  unique={self.selected.receipt.row}if self.selected is not None else set()
  self.core.last_selected_ca3_pole_indices=[]if self.selected is None else[self.selected.receipt.row]
  self.core.last_selected_ca3_pole_saliences=[]if self.selected is None else[float(self.ro.w_ca3_salience[self.selected.receipt.row])]
  self.core.last_selected_ca3_pole_resonances=list(resonances)
  self.emit(dict(stage="scoped_selected_row",mode=self.mode,source=self.event.source_id if self.event else None,row=self.selected.receipt.row if self.selected else None,selected_sha=data_sha256(p),candidate_rows=sorted(unique),authority=self.selected is not None))
 def apical(self,actual_syntax_query):
  if not bool(getattr(self.core,"apical_feedback_enabled",False)):return None
  req(self.lease is not None,"apical read without current actual scope")
  if self.selected is None:
   self.lease._check(self.ro)
   result=dict(pole_idx=None,resonance=0.,trace=[],trace_status="no_authority",reason="no_selected_explicit_current_row")
  else:result=self.lease.apical_context(self.ro,self.selected.vector,actual_syntax_query,self.selected.receipt)
  self.emit(dict(stage="scoped_apical",mode=self.mode,source=self.event.source_id if self.event else None,row=result["pole_idx"],trace_status=result["trace_status"],reason=result.get("reason"),resonance=result["resonance"],actual_syntax_query_sha=data_sha256(actual_syntax_query)))
  return result
 @contextlib.contextmanager
 def scope(self,training=False):
  core=self.core;ro=self.ro;self.writer._check(core)
  req(getattr(core,"ca3_contrast_memory",None)is None,"unqualified competing CA3 transport")
  old_prepare=core._prepare_language_query;old_batch=ro.imprint_response_batch_vectorized
  def prepare(prompt,q_raw,*args,**kw):
   self.begin(prompt,training)
   req(kw.get("query_preparation_mode","native")=="native"and not kw.get("enable_multi_hop",False),"unsupported scoped query mode")
   result=old_prepare(prompt,q_raw,*args,**kw)
   req(len(result[1])==1,"unsupported native multi-pole result")
   return result
  def batch(*a,**kw):
   self.end_query() # No read lease remains across actual CA3 bank writes.
   return old_batch(*a,**kw)
  def forbidden(*a,**kw):raise RuntimeError("unscoped global CA3 row resolution/multihop in witnessed pilot")
  try:
   with contextlib.ExitStack()as stack:
    stack.enter_context(hook(core,"_prepare_language_query",functools.wraps(old_prepare)(prepare)))
    stack.enter_context(hook(ro,"clean_up_stimulus_in_ca3_attractor",self.cleanup))
    stack.enter_context(hook(core,"_record_pole_telemetry_from_vectors",self.telemetry))
    stack.enter_context(hook(core,"_language_apical_context",self.apical))
    stack.enter_context(hook(ro,"resolve_episode_pole",forbidden))
    stack.enter_context(hook(ro,"discover_second_hop_ca3_pole",forbidden))
    if training:stack.enter_context(hook(ro,"imprint_response_batch_vectorized",functools.wraps(old_batch)(batch)))
    yield
  finally:self.end_query()

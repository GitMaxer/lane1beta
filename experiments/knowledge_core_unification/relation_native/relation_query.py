"""Actual pinned relation source query/selection harness candidate.
Source role cue must occur in actual native clause IDs and selected tensor object.
Pure stable anchor q; context transported only in actual native token scope.
"""
import contextlib,functools,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
import panel as rp
import relational_fact_proposal as lp
import relation_writer as rw
import relation_token as rt
from reader import ReadLease,Decision
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
from scoped_writer import hook
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
PINS={lp:"93b2a5d20a6b7cdb1ab20f32d176bec59403c6286def39618bb8555b52017848",rw:"ae9b78fb1a5502677e33d9fb5ee596151c86a7e804db0fdc8ea103d0a1cca974",rt:"3512f2491d8f5c47bf6d6c4b6efb7275f3d7663339cc5b0578d2ce97087d0ce5"}
class RelationQuery:
 def __init__(self,core,writer,mode,emit):
  req(mode in rt.MODES and isinstance(writer,rw.RelationWriter)and all(sha(Path(m.__file__).read_bytes())==h for m,h in PINS.items()),"exact relation query scope")
  self.core=core;self.writer=writer;self.ro=writer.ro;self.mode=mode;self.emit=emit
  self.lease=None;self.source_scope=None;self.fact_read=None;self.fact_permit=None;self.fact_status=None;self.event=None;self.receipt=None;self.context=None;self.prompt_ids=None;self.decisions=[];self.proposals=[];self.selected=None;self.clauses=[];self.in_clause=False
 def end_query(self):
  if self.fact_read is not None:self.fact_read.close()
  if self.fact_permit is not None:self.writer.fact_registry.release(self.fact_permit)
  if self.lease is not None:self.lease.close()
  if self.source_scope is not None:self.source_scope.close()
  self.lease=self.source_scope=self.fact_read=self.fact_permit=self.fact_status=self.event=self.receipt=self.context=self.prompt_ids=self.selected=None
  self.decisions=[];self.proposals=[];self.clauses=[];self.in_clause=False
  self.writer.current_event=None;self.writer.current_receipt=None
 def begin(self,prompt,train):
  self.end_query();self.writer._check(self.core);self.prompt_ids=tuple(self.core.encode_text(prompt))
  self.event,self.receipt,self.context=self.writer.begin_source(self.core,prompt,self.prompt_ids,_GPT2_BYTE_DECODER,train=train)
  self.lease=ReadLease(self.ro,self.writer.scope,self.writer.rows)
  if self.event is not None:
   self.source_scope=lp.SourceScope(self.core,self.event,self.receipt,self.context,self.writer.registry,self.writer.fact_registry,self.prompt_ids,_GPT2_BYTE_DECODER,self.writer.events)
   if self.source_scope._source_valid:
    c=self.source_scope._spans[self.receipt.role]
    req(sum(self.prompt_ids[i:i+len(c)]==c for i in range(len(self.prompt_ids)-len(c)+1))==1,"unique aligned actual cue BPE occurrence")
  self.emit(dict(stage="relation_query_begin",mode=self.mode,source=self.event.source_id if self.event else None,role=self.event.cue.role if self.event else None,context=self.event.context.literal if self.event else None,operation=self.event.operation if self.event else None,receipt=self.receipt.occurrence_id if self.receipt else None,key=self.receipt.key if self.receipt else None,actual_source_ids=list(self.prompt_ids),rows=len(self.writer.rows),train=train))
 def cleanup(self,q,q_sdr2048=None,beta=18.,recent_poles=None):
  req(self.lease is not None and self.in_clause and rt.valid(q),"actual relation clause query scope")
  self.writer._check(self.core);p=None;raw=q;reason="no_current_source"
  if self.source_scope is not None:
   candidates=[c for c in self.clauses if c is not None and c.q is q]
   if len(candidates)==1:
    p=self.source_scope.propose(self.core,candidates[0],q,qualification="source_only");reason=self.source_scope.last_reason
   else:reason="no_unique_actual_clause_object"
  if p is None:
   self.lease._check(self.ro)
   d=Decision("NO_AUTHORITY",F.normalize(raw.detach(),dim=0).clone(),(),dict(row=None,resonance=0.,salience=1.,no_match=True,consolidated_boost=False),reason=reason)
  else:
   # Pure stable source anchor; independent context residual is never part of
   # memory identity. Actual read support uses original q_sdr clause evidence.
   q=p.anchor64
   d=self.lease.cleanup(self.ro,self.event.prompt,self.receipt,q,q_sdr2048,recent_poles=recent_poles)
   req(d.status!="STOCK_NO_WITNESS"and not d.execution_permitted,"unqualified global read")
  t=d.telemetry
  self.ro.last_top_pole_idx=-1 if t["row"] is None else t["row"];self.ro.last_top_pole_resonance=t["resonance"];self.ro.last_top_pole_salience=t["salience"];self.ro.last_ca3_no_match=t["no_match"];self.ro.last_consolidated_boost_applied=t["consolidated_boost"]
  self.decisions.append(d)
  if p is not None:self.proposals.append((d,p))
  self.emit(dict(stage="relation_cleanup",mode=self.mode,source=self.event.source_id if self.event else None,status=d.status,reason=d.reason,row=d.receipt.row if d.receipt else None,authority=d.authority,source_proposal=p is not None,raw_q_sha=data_sha256(raw),actual_q_sha=data_sha256(q),actual_sdr_sha=data_sha256(q_sdr2048)if q_sdr2048 is not None else None,selected_sha=data_sha256(d.vector),anchor_sha=data_sha256(p.anchor64)if p is not None else None,context_residual_sha=data_sha256(p.context_residual64)if p is not None else None,actual_resonance=t["resonance"],actual_clause_ids=list(candidates[0].ids)if self.source_scope is not None and len(candidates)==1 else None))
  return d.vector,list(d.candidates)
 def telemetry(self,poles,resonances):
  req(self.lease is not None and len(poles)==1 and len(resonances)==1,"single actual native relation source pole")
  v=poles[0];ds=[d for d in self.decisions if d.vector is v]
  req(len(ds)<=1,"duplicate actual issued object")
  d=ds[0]if ds else None
  self.selected=d if d is not None and d.receipt is not None and d.authority else None
  found=[p for old,p in self.proposals if old is d];req(len(found)<=1,"duplicate current source proposal")
  if found:self.source_scope.bind_selected(self.core,found[0],v)
  self.core.last_selected_ca3_pole_indices=[]if self.selected is None else[self.selected.receipt.row]
  self.core.last_selected_ca3_pole_saliences=[]if self.selected is None else[float(self.ro.w_ca3_salience[self.selected.receipt.row])]
  self.core.last_selected_ca3_pole_resonances=list(resonances)
  self.emit(dict(stage="relation_selected",mode=self.mode,source=self.event.source_id if self.event else None,row=self.selected.receipt.row if self.selected else None,source_proposal=bool(found),authority=self.selected is not None,selected_sha=data_sha256(v),object_issued=d is not None))
 def fact_context(self,core,proposal,syntax_query,prefix,pos):
  # Called ONLY inside exact actual token frame. Geometry never asks facts.
  req(core is self.core and self.source_scope is not None and self.source_scope.validate_current(core,proposal),"current actual source proposal")
  if self.selected is None:return rt.no_trace("no_actual_selected_source_row")
  if self.fact_status is None:
   self.fact_status,self.fact_permit=self.writer.qualify_fact(self.event.source_id)
  if self.fact_permit is None:return rt.no_trace("fact_slot_"+self.fact_status)
  if not self.writer.current_fact(self.event.source_id,self.fact_permit):return rt.no_trace("fact_permit_revoked")
  if self.fact_read is None:self.fact_read=self.writer.fact_bank.read_scope(self.ro,self.lease)
  cue=self.writer.cues.get(self.event.source_id)
  if cue is None:return rt.no_trace("no_current_declared_query_slot")
  result=self.fact_read.apical_context(cue,self.selected,syntax_query,prefix=prefix,pos=pos)
  if result["trace_status"]!="unique":return rt.no_trace(result.get("reason","no_current_fact_trace"))
  req(self.writer.current_fact(self.event.source_id,self.fact_permit),"current independent fact permit after actual trace lookup")
  return result
 @contextlib.contextmanager
 def scope(self,training=False):
  core=self.core;ro=self.ro;self.writer._check(core)
  req(getattr(core,"ca3_contrast_memory",None)is None,"competing CA3 transport")
  old_prepare=core._prepare_language_query;old_batch=ro.imprint_response_batch_vectorized
  def prepare(prompt,q_raw,*args,**kw):
   self.begin(prompt,training)
   req(kw.get("query_preparation_mode","native")=="native"and not kw.get("enable_multi_hop",False),"unsupported query route")
   # Actual fallback clone may be installed by the outer native training observer
   # after this scope begins. Bind current actual clause callable at invocation.
   actual_clause=core.compute_clause_attractor_poles
   def clause(*a,**k):return invoke_clause(actual_clause,*a,**k)
   with hook(core,"compute_clause_attractor_poles",functools.wraps(actual_clause)(clause)):
    result=old_prepare(prompt,q_raw,*args,**kw)
   req(len(result[1])==1,"unsupported native multi-pole result");return result
  def invoke_clause(actual_clause,*a,**kw):
   req(not self.in_clause and self.lease is not None,"actual relation clause phase")
   self.in_clause=True;old_stim=core.compute_stimulus_vec64
   def stimulus(ids):
    y=old_stim(ids)
    if self.source_scope is not None:self.clauses.append(self.source_scope.capture_clause(core,ids,y))
    return y
   try:
    with hook(core,"compute_stimulus_vec64",functools.wraps(old_stim)(stimulus)):return actual_clause(*a,**kw)
   finally:self.in_clause=False
  def batch(*a,**kw):self.end_query();return old_batch(*a,**kw)
  def forbidden(*a,**kw):raise RuntimeError("unscoped global CA3 row or multihop")
  token=rt.NativeTokenScope(core,self,self.mode,self.emit)
  # Emit handler follows original panel's temporary query.emit replacement.
  token.emit=lambda r:self.emit(r)
  try:
   with contextlib.ExitStack()as stack:
    stack.enter_context(hook(core,"_prepare_language_query",functools.wraps(old_prepare)(prepare)))
    stack.enter_context(hook(ro,"clean_up_stimulus_in_ca3_attractor",self.cleanup))
    stack.enter_context(hook(core,"_record_pole_telemetry_from_vectors",self.telemetry))
    stack.enter_context(hook(ro,"resolve_episode_pole",forbidden));stack.enter_context(hook(ro,"discover_second_hop_ca3_pole",forbidden))
    if training:stack.enter_context(hook(ro,"imprint_response_batch_vectorized",functools.wraps(old_batch)(batch)))
    stack.enter_context(token.scope())
    yield
  finally:self.end_query()

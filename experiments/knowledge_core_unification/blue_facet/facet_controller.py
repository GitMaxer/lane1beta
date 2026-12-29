"""Explicit new candidate, original controller for all non-address mechanics."""
import hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
import reader
from reader import Decision
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
import role_source_panel as rp
import stable_scoped_query as original
from stable_scoped_query import req,sha
import facet_support as sc
import facet_writer as sw
import facet_source as fs
class QueryController(original.QueryController):
 def __init__(self,core,writer,mode,emit):
  req(type(writer)is sw.ScopedWriter and mode=='stable_role','typed facet owner')
  req(all(sha(Path(m.__file__).read_bytes())==pin for m,pin in ((fs,"002cb76ff378a6a166e15ec9283df856886ed518f84bafb493dc5ee6fc727b43"),(sc,"666215fd5ac441904a40faee4c7132c98b229a28b7f7365b48bcec93892efc8c"),(sw,"2fe202548182ed456f75fb4654c1b6d61d1bb6db4c47d1e0f46f64493f7ffaab"))),"exact typed source candidate")
  super().__init__(core,writer,mode,emit)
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
   geometry=dict(facet_scope=report["facet_scope"],source_ids=list(report["source_ids"]),span_ids={k:list(v)for k,v in report["span_ids"].items()},role=report["role"],angle=report["angle"],anchor=data_sha256(report["anchor"]),context_residual=data_sha256(report["residual"]),raw_q=data_sha256(raw),mixed_q=data_sha256(q),actual_anchor_cosine=float((report["anchor"]*q).sum()))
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

"""Canonical source geometry, native read/apical/lease unchanged."""
import hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
import reader
from reader import Decision
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
import stable_scoped_query as original
from stable_scoped_query import req,sha
import alias_support as sc
import alias_writer as sw
import alias_ledger as al
import alias_scope as asp
class QueryController(original.QueryController):
 def __init__(self,core,writer,mode,emit):
  req(type(writer)is sw.ScopedWriter and mode=='stable_role','canonical typed owner')
  req(all(sha(Path(m.__file__).read_bytes())==pin for m,pin in ((al,"98d06b12f108e729ed1e76fbd158bc37e6867402f0550ab8f092ec805d0ea3dd"),(asp,"1578c001dc416cf3cf5a9ae7d4a394b5f24411373d815e8326355d7094628a33"),(sw,"f6d6a64a54a1bb101b6f1a0063230a94aa519b733c1b7fda2ca9a4ba78bc75d9"),(sc,"f74ac17b7579b4b894eb529f5a558fa00eff9d7a8de8bc1c52222906d62bd5ad"))),"exact canonical experiment source")
  super().__init__(core,writer,mode,emit)
 def begin(self,prompt,train):
  super().begin(prompt,train)
  self.emit(dict(stage='canonical_begin',source=self.event.source_id if self.event else None,raw_key=self.receipt.key if self.receipt else None,canonical_key=self.writer.scope.canonical_key(self.receipt)if self.receipt else None))
 def cleanup(self,q,q_sdr2048=None,beta=18.,recent_poles=None):
  req(self.lease is not None,"no current actual source lease")
  self.writer._check(self.core)
  req(isinstance(q,torch.Tensor)and q.dtype==torch.float32 and q.device.type=="cpu"and q.shape==(64,)and bool(torch.isfinite(q).all())and float(q.norm())>0,"actual scoped input query")
  if q_sdr2048 is not None:req(isinstance(q_sdr2048,torch.Tensor)and q_sdr2048.dtype==torch.float32 and q_sdr2048.shape==(2048,)and bool(torch.isfinite(q_sdr2048).all()),"actual scoped SDR")
  raw=q;geometry=None;support_check=None
  # No source transformation before independently current correct-role witness.
  if self.receipt is not None and (self.writer.writer_active or self.writer.scope.eligible_rows(self.ro,self.writer.rows,self.receipt)):
   req(self.event is not None and self.event.selected() is not None,"source role operation")
   q,report=sc.address(self.core,self.event,self.prompt_ids,raw,_GPT2_BYTE_DECODER,self.receipt,self.writer.registry,self.writer.ledger,sham=self.mode=="role_neutral")
   geometry=dict(canonical_id=report["canonical_id"],reference=report["reference"],ref_ids=list(report["ref_ids"]),source_ids=list(report["source_ids"]),span_ids={k:list(v)for k,v in report["span_ids"].items()},role=report["role"],angle=report["angle"],anchor=data_sha256(report["anchor"]),context_residual=data_sha256(report["residual"]),raw_q=data_sha256(raw),mixed_q=data_sha256(q),actual_anchor_cosine=float((report["anchor"]*q).sum()))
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

"""Scoped actual selected-row evidence, optional native apical resolver transport.

No response/teacher target data. The existing native apical function reads its own
actual trace after a source-bound, exact selection certificate. Experimental only.
"""
from __future__ import annotations
import contextlib,functools,threading,hashlib,math
import torch
from provenance import Witness

def require(v,m):
 if not v:raise RuntimeError(m)
def digest(q):return hashlib.sha256(q.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
@contextlib.contextmanager
def hook(obj,name,fn):
 had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,fn)
 try:yield
 finally:
  require(vars(obj).get(name)is fn,'foreign hook')
  if had:setattr(obj,name,old)
  else:delattr(obj,name)

class AddressProvenance:
 def __init__(self,core,source_sha,emit,*,enable_apical=False):
  require(type(source_sha)is str and len(source_sha)==64 and callable(emit),'sealed source scope')
  self.core=core;self.ro=core.dendritic_plateau_readout;self.source_sha=source_sha;self.emit=emit;self.enabled=enable_apical
  self.witness=Witness(self.ro);self.selected=None;self.prepared=None;self.thread=None;self.active_token=False;self.closed=False
 def check(self):require(self.thread==threading.get_ident()and self.core.dendritic_plateau_readout is self.ro and not self.closed,'one native source owner/thread')
 def valid(self):
  if self.selected is None or self.prepared is None:return None
  p,row=self.selected
  if self.witness.selected_row(p)!=row or not torch.equal(self.prepared,p):return None
  return row
 def cleanup(self,original,*args,**kwargs):self.check();return self.witness.cleanup(original,*args,**kwargs)
 def telemetry(self,original,vs,res):
  self.check();original(vs,res)
  if len(vs)!=1:return
  p=vs[0];row=self.witness.selected_row(p)
  if row is None:return
  old=self.core.last_selected_ca3_pole_indices[0]if self.core.last_selected_ca3_pole_indices else None
  require(row<len(self.ro.w_ca3_salience),'actual selected row')
  self.core.last_selected_ca3_pole_indices=[row];self.core.last_selected_ca3_pole_saliences=[round(float(self.ro.w_ca3_salience[row]),4)];self.selected=(p,row)
  self.emit(dict(stage='selected_provenance',source_sha=self.source_sha,stock_telemetry=old,actual_selected=row,pole_sha=digest(p),resonance=res[0]if res else None))
 def prepare_result(self,result):
  self.check();q,poles,*_=result
  if self.selected is not None and len(poles)==1 and poles[0] is self.selected[0]and q is self.selected[0]:self.prepared=q
  else:self.prepared=None
  return result
 def token(self,original,q,*args,**kwargs):
  self.check();require(not self.active_token,'nested actual token path')
  self.active_token=self.enabled and self.valid()is not None and torch.equal(q,self.prepared)
  try:return original(q,*args,**kwargs)
  finally:self.active_token=False
 def apical(self,original,q):
  self.check();row=self.valid()
  if not self.active_token or row is None or not bool(getattr(self.core,'apical_feedback_enabled',False)):return original(q)
  if q.dtype!=self.ro.w_ca3_attractors.dtype or q.device!=self.ro.w_ca3_attractors.device or q.shape!=self.prepared.shape or not bool(torch.isfinite(q).all()):return original(q)
  norm=torch.nn.functional.normalize(q.detach().float(),dim=0);score=float((self.ro.w_ca3_attractors[row:row+1]@norm)[0]);threshold=float(self.ro.apical_min_resonance)
  if not math.isfinite(score)or not math.isfinite(threshold)or score<threshold+1e-6:return original(q)
  resolver=self.ro.resolve_episode_pole;oldrow,oldscore=resolver(q)
  # Native context internally derives its trace/status/cue; only actual row
  # identity passed to its existing resolver. The original resolver still
  # handles calls for any other tensor object or changed live bank.
  def selected_only(x):
   if x is q and self.valid()==row:return row,score
   return resolver(x)
  from ziwago.organism import flat as fm
  old_cache_exists='_apical_episode_cache'in vars(self.core);old_cache=vars(self.core).get('_apical_episode_cache');admissions=fm._APICAL_CACHE_ADMISSIONS;old_admitted=admissions.get(self.core)
  self.core._apical_episode_cache=None
  try:
   with hook(self.ro,'resolve_episode_pole',selected_only):result=original(q)
   self.emit(dict(stage='apical_provenance',source_sha=self.source_sha,native_original_row=oldrow,native_original_resonance=oldscore,witnessed_row=row,witness_resonance=score,actual_returned_row=None if result is None else result.get('pole_idx'),actual_status=None if result is None else result.get('trace_status'),syntax_query_sha=digest(q)))
   return result
  finally:
   if old_cache_exists:self.core._apical_episode_cache=old_cache
   else:delattr(self.core,'_apical_episode_cache')
   if old_admitted is None:admissions.pop(self.core,None)
   else:admissions[self.core]=old_admitted
 @contextlib.contextmanager
 def scope(self):
  require(self.thread is None and not self.closed,'single ephemeral source provenance');self.thread=threading.get_ident();core=self.core;ro=self.ro
  cleanup=ro.clean_up_stimulus_in_ca3_attractor;telemetry=core._record_pole_telemetry_from_vectors;prepare=core._prepare_language_query;token=core._language_token_components;apical=core._language_apical_context
  @functools.wraps(cleanup)
  def cp(*a,**kw):return self.cleanup(cleanup,*a,**kw)
  @functools.wraps(telemetry)
  def te(vs,res):return self.telemetry(telemetry,vs,res)
  @functools.wraps(prepare)
  def pr(prompt,*a,**kw):
   self.check();require(hashlib.sha256(prompt.encode()).hexdigest()==self.source_sha,'exact actual source SHA');return self.prepare_result(prepare(prompt,*a,**kw))
  @functools.wraps(token)
  def tk(q,*a,**kw):return self.token(token,q,*a,**kw)
  @functools.wraps(apical)
  def ap(q):return self.apical(apical,q)
  try:
   with contextlib.ExitStack()as stack:
    for obj,name,fn in ((ro,'clean_up_stimulus_in_ca3_attractor',cp),(core,'_record_pole_telemetry_from_vectors',te),(core,'_prepare_language_query',pr),(core,'_language_token_components',tk),(core,'_language_apical_context',ap)):
     stack.enter_context(hook(obj,name,fn))
    yield self
  finally:self.selected=None;self.prepared=None;self.witness.close();self.closed=True;self.thread=None

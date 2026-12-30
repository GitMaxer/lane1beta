"""Owner-bound research seam in a per-instance clone of the exact native teacher.

This is a synchronous disposable-owner diagnostic, not a production security boundary.
A native failure after plasticity begins invalidates and discards the owner; scope
cleanup restores bindings, not a partially updated organism.
"""
import asyncio,base64,contextlib,hashlib,inspect,math,os,sys,threading
import torch
from position_writer_guard import PositionScope,require
from credit import candidate,native_update,PIN,sha
from phase_error import contrast,EOS
from phase_sham import sham
from temporal_dose_v18 import match_slot
from v18_adapter import sha_obj
def raw_f32(t):
 require(t.dtype==torch.float32 and t.device.type=="cpu" and 0<t.numel()<=512*50257,"bounded exact raw prewrite float32")
 b=t.detach().contiguous().numpy().tobytes();return dict(shape=list(t.shape),sha256=hashlib.sha256(b).hexdigest(),b64=base64.b64encode(b).decode())

def current_task():
 try:return asyncio.current_task()
 except RuntimeError:return None

def execution_identity():return os.getpid(),threading.get_ident(),current_task()

class LiveScope(PositionScope):
 def __init__(self,loop,Q,arm,emit,*,X=None,targets=None,floor=None,budget=None):
  super().__init__(loop,'stock_observe')
  require(arm in ('stock','protected','norm_sham','compensated','onset_compensated','slack_compensated','phase_slack','phase_capped','slack_capped','sham_capped') and callable(emit),'fixed research arm/observer')
  require(type(Q)is torch.Tensor and Q.dtype==torch.float64 and Q.device.type=='cpu' and Q.ndim==2 and Q.size(0)==loop.d_features and 1<=Q.size(1)<=min(32,Q.size(0)) and bool(torch.isfinite(Q).all()),'bounded observed A train-only span')
  self.Q=Q.detach().clone();self._q_version=self.Q._version;self._q_sha=sha(self.Q)
  require(torch.allclose(self.Q.T@self.Q,torch.eye(self.Q.size(1),dtype=self.Q.dtype),atol=1e-8,rtol=0),'orthonormal A train-only span')
  self.arm=arm;self._arm=arm;self.emit=emit;self.credit=None;self._execution=None;self._ns=None;self._ticket=None;self._spent=False
  self.budget=budget
  require((budget is not None)==(arm in ('phase_capped','slack_capped','sham_capped')),'explicit dose ledger')
  self.ref=None
  if arm in ('slack_compensated','phase_slack','phase_capped','slack_capped','sham_capped'):
   require(type(X)is torch.Tensor and X.dtype==torch.float32 and X.device.type=='cpu'and X.ndim==2 and 1<=X.shape[0]<=32 and X.shape[1]==loop.d_features and bool(torch.isfinite(X).all()),'bounded actual train reference')
   require(type(targets)is torch.Tensor and targets.dtype==torch.long and targets.device.type=='cpu'and targets.shape==(X.shape[0],)and bool(((targets>=0)&(targets<loop.w_projector.size(1))).all()),'actual train reference columns')
   require(type(floor)is torch.Tensor and floor.dtype==torch.float64 and floor.device.type=='cpu'and floor.shape==(X.shape[0],loop.w_projector.size(1))and bool(torch.isfinite(floor).all())and bool((floor>=0.).all()),'all-vocab initial margin reserve')
   self.ref=tuple(z.detach().clone()for z in (X,targets,floor));self._refs_pin=tuple((z._version,sha(z))for z in self.ref)
  else:require(X is None and targets is None and floor is None,'reference supplied to non-slack arm')
 def _ref_controls(self):
  if self.ref is not None:require(tuple((z._version,sha(z))for z in self.ref)==self._refs_pin,'changed immutable old train reference')
 def _margins(self,W):
  X,t,_=self.ref;i=torch.arange(X.size(0));s=(X@W).double()
  return s[i,t,None]-s

 def _identity_ok(self):return self._execution is not None and self._execution==execution_identity()
 def _active_here(self):
  require(self.active and self.arm==self._arm and self._identity_ok() and vars(self.loop).get('_learn_token') is self.bound and self._ns is self.bound.__func__.__globals__ and self._ns.get('_update_projector')==self.update,'expired/foreign native projector scope')
 def _validate_binding(self,ns):
  require(ns.get('_update_projector') is native_update,'exact unique writer binding')
 def _uninstall(self):
  # The cloned namespace is private, not the global native function namespace.
  if self._ns is not None:self._ns['_update_projector']=native_update
  if self.active and vars(self.loop).get('_learn_token') is self.bound:
   super().__exit__(None,None,None)
  else:
   self.active=False;self.current=None;self.expected=None;self.record=None
  self._ns=None;self._execution=None;self._ticket=None;self.credit=None
 def _controls(self,mod=None):
  rate=self.loop.learning_rate
  require(getattr(self.loop,'projector_optimizer',None)=='sgd' and getattr(self.loop,'projector_weight_decay',None)==0. and type(rate) in (float,int) and math.isfinite(rate) and 0<rate<=.25,'unsupported native projector controls')
  if mod is not None:require(type(mod) in (float,int) and math.isfinite(mod) and mod>0 and rate*min(2.5,mod)<=.25,'unsupported native teacher gain')
  require(self.Q._version==self._q_version and sha(self.Q)==self._q_sha,'changed protected A span')
  self._ref_controls()
 def __enter__(self):
  require(not self._spent,'one use disposable native projector scope')
  require(hashlib.sha256(inspect.getsource(native_update).encode()).hexdigest()==PIN,'exact native projector writer')
  self._controls()
  self._spent=True;self._execution=execution_identity()
  try:
   super().__enter__()
   self._ns=self.bound.__func__.__globals__
   self._validate_binding(self._ns)
   self._ns['_update_projector']=self.update
   self._active_here()
  except BaseException:
   self._uninstall()
   raise
  return self
 def __exit__(self,etype,exc,tb):
  require(self._identity_ok(),'foreign native projector scope exit')
  try:
   require(self.active and vars(self.loop).get('_learn_token') is self.bound,'native projector scope binding changed')
   if etype is None:require(self.current is None and self._ticket is None and self.credit is None,'uncompleted native projector teacher')
  finally:self._uninstall()
  return False
 @contextlib.contextmanager
 def teacher(self,out,target,position,lesson_id,mod):
  self._active_here();self._controls(mod);require(self._ticket is None and self.credit is None,'nested/unfinished native projector teacher')
  with super().teacher(out,target,position,lesson_id,mod):
   c=self.current;w=self.loop.w_projector
   self._ticket=(c,w,w._version)
   try:yield self
   finally:self._ticket=None;self.credit=None
 def update(self,W,x,e,gain,**kw):
  self._active_here();c=self.current;t=self._ticket
  require(t is not None and c is t[0] and not c['result'] and c['writer'] and self.record is not None and 'actual_applied_norm' in self.record and self.credit is None,'unbound native teacher/encoder writer')
  # Authenticated exact cloned _learn_token call site: direct/foreign callbacks
  # are not a second general-purpose writer API, even during a valid teacher.
  frame=sys._getframe(1);local=frame.f_locals
  require(frame.f_code is self.bound.__func__.__code__ and frame.f_globals is self._ns and local.get('self') is self.loop and local.get('cortical_out') is c['out'] and local.get('target_token')==c['target'] and local.get('read') is x and local.get('device_error') is e and local.get('mod')==c['mod'],'not the exact cloned native writer call site')
  require(W is t[1] and W is self.loop.w_projector and W._version==t[2] and W.dtype==torch.float32 and W.device.type=='cpu' and W.ndim==2 and x.ndim==e.ndim==1 and W.shape==(x.numel(),e.numel()) and e.dtype==torch.float32 and e.device.type=='cpu' and bool(torch.isfinite(e).all()),'changed or malformed native projector')
  require(self.Q._version==self._q_version and sha(self.Q)==self._q_sha,'changed protected A span')
  require(kw.get('optimizer')=='sgd' and kw.get('weight_decay')==0. and type(gain) in (float,int) and math.isfinite(gain) and 0<gain<=.25 and gain==self.loop.learning_rate*c['mod'],'unsupported actual native gain/optimizer')
  self._ref_controls()
  error_receipt=None
  raw_x=raw_f32(x);raw_e=raw_f32(e)
  logits=local.get('logits');teacher_col=local.get('target_position')
  require(type(logits)is torch.Tensor and logits.dtype==torch.float32 and logits.device.type=='cpu' and logits.shape==e.shape and type(teacher_col)is int and teacher_col==self.loop.token_to_col[c['target']],'actual full native teacher prewrite logits and column')
  check=-torch.softmax(logits,dim=0);check[teacher_col]+=1.
  require(torch.equal(check.to(e),e),'actual native softmax error recomputation')
  raw_logits=raw_f32(logits)
  if self.arm in ('phase_slack','phase_capped','sham_capped'):
   original_error_sha=sha(e)
   require(EOS in self.loop.token_to_col and c['target'] in self.loop.token_to_col,'actual native EOS and teacher vocabulary')
   target_col=int(self.loop.token_to_col[c['target']]);eos_col=int(self.loop.token_to_col[EOS])
   original=e
   if self.arm=='sham_capped':
    e,error_receipt=sham(e,target_col,eos_col,c['role'],c['lesson_id'],c['position'])
   else:
    e,error_receipt=contrast(e,target_col,eos_col,c['role'])
    error_receipt['actual_cosine']=float(original.double()@e.double()/(original.double().norm()*e.double().norm()))
   error_receipt.update(original_error_sha=original_error_sha,candidate_error_sha=sha(e),actual_phase=c['role'],actual_teacher_col=target_col,actual_eos_col=eos_col)
  base=self.arm if self.arm in ('stock','protected','norm_sham')else 'protected'
  y,rec=candidate(x,self.Q,base);alpha=0.;scale=1.
  if self.arm in ('slack_compensated','phase_slack','phase_capped','slack_capped','sham_capped'):
   X,targets,floor=self.ref;gap=self._margins(W)-floor
   require(float(gap.min())>=-2e-5,'old static reference margin already outside reserve')
   p=x.double()-y.double();ed=e.double();drift=gain*(X.double()@p)[:,None]*(ed[targets,None]-ed[None,:]);mask=drift < -1e-12
   cap=float((gap[mask].clamp_min(0)/(-drift[mask])).min())if bool(mask.any())else math.inf
   alpha=min(1.,.98*cap/1.5);y=(y.double()+alpha*p).float()
   scale=min(1.5,float(x.double().norm()/y.double().norm()))if float(y.norm())>0 else 1.
  elif self.arm=='compensated' or self.arm=='onset_compensated'and c['role']!='STOP':
   scale=min(1.5,1./rec['ratio'])if rec['ratio']>0 else 1.
  if scale!=1.:y=y*scale
  dose_scale=1.
  if self.budget is not None:
   cap=self.budget.offer(c)
   proposal=match_slot(W,y,e,gain,cap)
   dose_scale=proposal['scale']
   require(proposal['certificate']['before']==c['w_before'],'certificate exact actual raw prewrite W')
   y=y*dose_scale
   require(sha(y)==proposal['certificate']['write_read_sha'] and sha(e)==proposal['certificate']['error_sha'],'actual represented write vectors')
  else:proposal=None
  yn=float(y.double().norm());require(yn<=rec['read_norm']*(1+1e-6),'no stock-norm amplification')
  rec.update(compensation=scale,dose_scale=dose_scale,alpha=alpha,update_read_norm=yn,candidate_sha=sha(y),protected_component_norm=float((self.Q.T@y.double()).norm()))

  # Original gain, error, and writer are unchanged. Only its last rank-one direction changes.
  write_x=raw_f32(y);write_e=None if sha(e)==raw_e['sha256'] else raw_f32(e)
  raw,applied=native_update(W,y,e,gain,**kw)
  if proposal is not None:
   require(applied==proposal['actual'] and sha(W)==proposal['certificate']['expected_after'],'actual native writer equals FP32 rounded V18 certificate')
  if self.arm in ('slack_compensated','phase_slack','phase_capped','slack_capped','sham_capped'):
   minimum=float((self._margins(W)-self.ref[2]).min());require(minimum>=-2e-5,'actual rounded full-vocab old reference margin reserve violated')
   rec.update(old_reference_margin_after=minimum,direction_alignment=float(x.double()@y.double()/x.double().square().sum()),static_train_reference_count=len(self.ref[1]),full_vocabulary=W.size(1),heldout_fit=False)

  en=float(e.double().norm());rec.update(arm=self.arm,lesson_id=c['lesson_id'],position=c['position'],target=c['target'],role=c['role'],gain=gain,error_norm=en,error_sha=sha(e),requested_native_norm=raw,applied_native_norm=applied,original_requested_norm=rec['read_norm']*en*gain,protected_requested_norm=rec['ratio']*rec['read_norm']*en*gain,projected_score_change_bound=rec['protected_component_norm']*en*gain)
  rec.update(raw_prewrite_read=raw_x,raw_prewrite_error=raw_e,raw_prewrite_logits=raw_logits,actual_teacher_col=teacher_col,actual_write_read=write_x,actual_write_error=write_e,proposal=proposal,native_prewrite_W=c['w_before'])
  if error_receipt is not None:rec['phase_error']=error_receipt
  self.credit=rec
  return raw,applied
 def result(self,r):
  self._active_here();require(self._ticket is not None and self.current is self._ticket[0],'unbound native projector result')
  super().result(r);z=self.rows[-1]
  if z['scored']:
   require(self.credit is not None and abs(z['w_applied']-self.credit['applied_native_norm'])<=1e-6,'actual projector receipt missing')
   if self.budget is not None:self.credit['dose']=self.budget.settle(z,self.credit['applied_native_norm'])
   self.emit(dict(stage='live_W',**self.credit,w_before=z['w_before'],w_after=z['w_after'],scored=True,ticks=list(z['ticks']),writer_receipt_sha=sha_obj(z)))
  else:
   require(self.credit is None,'eventless projector mutation')
   extra={} if self.budget is None else dict(dose=self.budget.settle(z,0.))
   self.emit(dict(stage='live_W',**extra,arm=self.arm,lesson_id=z['lesson_id'],role=z['role'],position=z['position'],target=z['target'],scored=False,applied_native_norm=0.,w_before=z['w_before'],w_after=z['w_after'],ticks=list(z['ticks']),writer_receipt_sha=sha_obj(z)))
  self.credit=None

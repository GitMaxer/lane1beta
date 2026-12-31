"""Owner-bound research seam in a per-instance clone of the exact native teacher.

This is a synchronous disposable-owner diagnostic, not a production security boundary.
A native failure after plasticity begins invalidates and discards the owner; scope
cleanup restores bindings, not a partially updated organism.
"""
import asyncio,contextlib,hashlib,inspect,math,os,sys,threading
import torch
from position_writer_guard import PositionScope,require
from credit import candidate,native_update,PIN,sha

def current_task():
 try:return asyncio.current_task()
 except RuntimeError:return None

def execution_identity():return os.getpid(),threading.get_ident(),current_task()

class LiveScope(PositionScope):
 def __init__(self,loop,Q,arm,emit):
  super().__init__(loop,'stock_observe')
  require(arm in ('stock','protected','norm_sham') and callable(emit),'fixed research arm/observer')
  require(type(Q)is torch.Tensor and Q.dtype==torch.float64 and Q.device.type=='cpu' and Q.ndim==2 and Q.size(0)==loop.d_features and 1<=Q.size(1)<=min(32,Q.size(0)) and bool(torch.isfinite(Q).all()),'bounded observed A train-only span')
  self.Q=Q.detach().clone();self._q_version=self.Q._version;self._q_sha=sha(self.Q)
  require(torch.allclose(self.Q.T@self.Q,torch.eye(self.Q.size(1),dtype=self.Q.dtype),atol=1e-8,rtol=0),'orthonormal A train-only span')
  self.arm=arm;self._arm=arm;self.emit=emit;self.credit=None;self._execution=None;self._ns=None;self._ticket=None;self._spent=False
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
  y,rec=candidate(x,self.Q,self.arm)
  # Original gain, error, and writer are unchanged. Only its last rank-one direction changes.
  raw,applied=native_update(W,y,e,gain,**kw)
  en=float(e.double().norm());rec.update(arm=self.arm,lesson_id=c['lesson_id'],position=c['position'],target=c['target'],role=c['role'],gain=gain,error_norm=en,error_sha=sha(e),requested_native_norm=raw,applied_native_norm=applied,original_requested_norm=rec['read_norm']*en*gain,protected_requested_norm=rec['ratio']*rec['read_norm']*en*gain,projected_score_change_bound=rec['protected_component_norm']*en*gain)
  self.credit=rec
  return raw,applied
 def result(self,r):
  self._active_here();require(self._ticket is not None and self.current is self._ticket[0],'unbound native projector result')
  super().result(r);z=self.rows[-1]
  if z['scored']:
   require(self.credit is not None and abs(z['w_applied']-self.credit['applied_native_norm'])<=1e-6,'actual projector receipt missing')
   self.emit(dict(stage='live_W',**self.credit,w_before=z['w_before'],w_after=z['w_after'],scored=True))
  else:
   require(self.credit is None,'eventless projector mutation')
   self.emit(dict(stage='live_W',arm=self.arm,lesson_id=z['lesson_id'],role=z['role'],position=z['position'],target=z['target'],scored=False,applied_native_norm=0.,w_before=z['w_before'],w_after=z['w_after']))
  self.credit=None

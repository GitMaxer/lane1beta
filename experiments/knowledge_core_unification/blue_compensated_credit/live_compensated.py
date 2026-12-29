"""Owner-bound research seam in a per-instance clone of the exact native teacher."""
import hashlib,inspect,math
import torch
from position_writer_guard import PositionScope,require
from credit import candidate,native_update,PIN,sha

class LiveScope(PositionScope):
 def __init__(self,loop,Q,arm,emit):
  super().__init__(loop,'stock_observe')
  self.Q=Q;self.arm=arm;self.emit=emit;self.credit=None
 def __enter__(self):
  require(hashlib.sha256(inspect.getsource(native_update).encode()).hexdigest()==PIN,'exact native projector writer')
  super().__enter__()
  ns=self.bound.__func__.__globals__
  require(ns['_update_projector'] is native_update,'exact unique writer binding')
  ns['_update_projector']=self.update
  return self
 def update(self,W,x,e,gain,**kw):
  c=self.current
  require(c is not None and self.credit is None and W is self.loop.w_projector and W.dtype==torch.float32 and W.device.type=='cpu' and W.shape==(x.numel(),e.numel()) and e.dtype==torch.float32 and bool(torch.isfinite(e).all()),'unbound actual W writer')
  require(kw['optimizer']=='sgd' and kw['weight_decay']==0. and math.isfinite(gain) and 0<gain<=.25 and gain==self.loop.learning_rate*c['mod'],'unsupported actual native gain/optimizer')
  base='stock' if self.arm=='stock' else 'protected'
  y,rec=candidate(x,self.Q,base)
  # Fixed compensation cap: recover the original local norm without exceeding it.
  # Fourth arm compensates actual content only; STOP remains strictly projected.
  compensate=self.arm=='compensated' or self.arm=='onset_compensated' and c['role']!='STOP'
  multiplier=min(1.5,1./rec['ratio']) if compensate and rec['ratio']>0 else 1.
  y=y*multiplier if multiplier!=1. else y
  updated=float(y.double().norm());require(updated<=rec['read_norm']*(1+1e-6),'no stock-norm amplification')
  rec.update(compensation=multiplier,update_read_norm=updated,protected_component_norm=float((self.Q.T@y.double()).norm()),candidate_sha=sha(y))
  # Original gain, error, and writer are unchanged. Only its last rank-one direction changes.
  raw,applied=native_update(W,y,e,gain,**kw)
  en=float(e.double().norm());rec.update(arm=self.arm,lesson_id=c['lesson_id'],position=c['position'],target=c['target'],role=c['role'],gain=gain,error_norm=en,error_sha=sha(e),requested_native_norm=raw,applied_native_norm=applied,original_requested_norm=rec['read_norm']*en*gain,protected_requested_norm=rec['ratio']*rec['read_norm']*en*gain,projected_score_change_bound=rec['protected_component_norm']*en*gain)
  self.credit=rec
  return raw,applied
 def result(self,r):
  super().result(r);z=self.rows[-1]
  if z['scored']:
   require(self.credit is not None and abs(z['w_applied']-self.credit['applied_native_norm'])<=1e-6,'actual projector receipt missing')
   self.emit(dict(stage='live_W',**self.credit,w_before=z['w_before'],w_after=z['w_after'],scored=True))
  else:
   require(self.credit is None,'eventless projector mutation')
   self.emit(dict(stage='live_W',arm=self.arm,lesson_id=z['lesson_id'],role=z['role'],position=z['position'],target=z['target'],scored=False,applied_native_norm=0.,w_before=z['w_before'],w_after=z['w_after']))
  self.credit=None

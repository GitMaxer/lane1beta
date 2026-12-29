"""Actual live scoped W writer with an all-vocabulary old TRAIN margin reserve."""
import math
import torch
from live_compensated import LiveScope,require
from credit import candidate,native_update,sha

class SlackScope(LiveScope):
 def __init__(self,loop,Q,X,targets,floor,emit):
  super().__init__(loop,Q,'slack_compensated',emit)
  self.X=X;self.targets=targets;self.floor=floor;self.i=torch.arange(X.size(0))
 def margins(self,W):
  scores=(self.X@W).double()
  return scores[self.i,self.targets,None]-scores
 def update(self,W,x,e,gain,**kw):
  c=self.current
  require(c is not None and self.credit is None and W is self.loop.w_projector and W.dtype==torch.float32 and W.device.type=='cpu' and W.shape==(x.numel(),e.numel()) and e.dtype==torch.float32 and bool(torch.isfinite(e).all()),'unbound actual W writer')
  require(kw['optimizer']=='sgd' and kw['weight_decay']==0. and math.isfinite(gain) and 0<gain<=.25 and gain==self.loop.learning_rate*c['mod'],'unsupported actual native gain/optimizer')
  # Current old reference scores, not heldout outcomes or a fitted decoder.
  margins=self.margins(W);gap=margins-self.floor
  require(float(gap.min())>=-2e-5,'old static reference margin already outside reserve')
  res,rec=candidate(x,self.Q,'protected');p=x.double()-res.double()
  # Compute on full 50,257 columns across every stored old TRAIN read.
  ed=e.double();drift=gain*(self.X.double()@p)[:,None]*(ed[self.targets,None]-ed[None,:])
  mask=drift < -1e-12
  cap=float((gap[mask].clamp_min(0)/(-drift[mask])).min()) if bool(mask.any()) else math.inf
  alpha=min(1.,.98*cap/1.5)
  y=(res.double()+alpha*p).float()
  scale=min(1.5,float(x.double().norm()/y.double().norm()))if float(y.norm())>0 else 1.
  y=y*scale
  yn=float(y.double().norm());require(yn<=rec['read_norm']*(1+1e-6),'no stock-norm amplification')
  raw,applied=native_update(W,y,e,gain,**kw)
  post=self.margins(W);minimum=float((post-self.floor).min())
  require(minimum>=-2e-5,'actual rounded full-vocab old reference margin reserve violated')
  en=float(e.double().norm());rec.update(arm=self.arm,lesson_id=c['lesson_id'],position=c['position'],target=c['target'],role=c['role'],gain=gain,error_norm=en,error_sha=sha(e),requested_native_norm=raw,applied_native_norm=applied,original_requested_norm=rec['read_norm']*en*gain,protected_requested_norm=rec['ratio']*rec['read_norm']*en*gain,projected_score_change_bound=float((self.Q.T@y.double()).norm())*en*gain,update_read_norm=yn,candidate_sha=sha(y),alpha=alpha,compensation=scale,old_margin_gap_before=float(gap.min()),old_reference_margin_after=minimum,direction_alignment=float(x.double()@y.double()/x.double().square().sum()),static_train_reference_count=len(self.targets),full_vocabulary=W.size(1),heldout_fit=False)
  self.credit=rec
  return raw,applied

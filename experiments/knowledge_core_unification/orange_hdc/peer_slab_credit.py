"""Wave6 interval credit on exact current native A source witnesses, research-only."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import numpy as np
import torch
import interval_credit as ic
from local_margin_credit import gaps
from native_flat_scope import require,t_sha
from ziwago.cortex import spiking_language as sl
PEER_SHA='1fc0392638163274bada334d3c022c85d0a0a59bbf9bea246a8cf97f763bb741'
MODES=('slab_stock','slab_current_projection','slab_protected','slab_sham')
def peer_pin():require(hashlib.sha256(Path(ic.__file__).read_bytes()).hexdigest()==PEER_SHA,'exact Wave6 H6 component')
def direction(x,W,e,gain,witnesses,mode):
 peer_pin();require(mode in MODES and x.device.type=='cpu'and x.dtype==torch.float32 and W.dtype==torch.float32,'reviewed native CPU geometry');
 if not witnesses:return x,dict(witness_count=0,threshold=None),None
 X=torch.stack([r['feature']for r in witnesses]).to(x);T=torch.tensor([r['target_col']for r in witnesses],dtype=torch.long);anchor=np.asarray([r['anchor_margin']for r in witnesses],np.float64);S=X@W;xx=np.ascontiguousarray(x.detach().numpy(),np.float32);ee=np.ascontiguousarray(e.detach().numpy(),np.float32);xa=np.ascontiguousarray(X.detach().numpy(),np.float32);sa=np.ascontiguousarray(S.detach().numpy(),np.float32);ta=np.ascontiguousarray(T.numpy(),np.int64)
 m,f,ok=ic.prepare(xa,sa,ta,anchor,xx,ee,float(gain));A,l,u,rivals=ic.intervals(xa,sa,ta,ee,float(gain),f,ok);q=ic.span_basis(A);r=xx.astype(np.float64);rawnorm=float(np.linalg.norm(r));z,solver=ic.project_closest(A,l,u,r);safe,status=ic.certify_ideal(xa,sa,ta,ee,float(gain),f,ok,A,l,u,r,z);slabnorm=float(np.linalg.norm(safe.astype(np.float64)))
 if mode=='slab_stock':v=xx;representation='stock'
 elif mode=='slab_sham':v=(r*(slabnorm/rawnorm)).astype(np.float32);representation='norm_sham'
 elif mode=='slab_current_projection':v,representation=ic.certify_ideal(xa,sa,ta,ee,float(gain),f,ok,A,l,u,r,r-q@(q.T@r))
 else:v=safe;representation=status
 cert=dict(witness_count=len(X),positive=int(ok.sum()),basis_rank=int(q.shape[1]),min_floor=float(f[ok].min())if ok.any()else None,solver=solver,representation=representation,rawnorm=rawnorm,slabnorm=slabnorm,candidate_norm=float(np.linalg.norm(v.astype(np.float64))),alignment=float(r@v.astype(np.float64)/(rawnorm**2)),ideal_floor_slack=None if not ok.any()else ic.score_slack(xa,sa,ta,ee,float(gain),v,f,ok))
 return torch.from_numpy(v).to(x),cert,(X,T,torch.from_numpy(f).to(x),torch.from_numpy(ok))

class PeerSlabCredit:
 def __init__(self,mode,bridge,witnesses):peer_pin();require(mode in MODES and type(witnesses)is list and len(witnesses)<=32,'bounded current native witnesses');self.mode=mode;self.bridge=bridge;self.witnesses=witnesses;self.receipts=[]
 @contextmanager
 def scope(self,loop,eos_id):
  require(loop.projector_optimizer=='sgd'and loop.projector_weight_decay==0. and loop.projector_updates_enabled,'actual native SGD');ids=tuple(loop.token_ids);old_learn=sl.SpikingLanguageLoop.learn;old_update=sl._update_projector;active=None;mark=len(self.receipts)
  def learn(owner,out,target_token,token_ids=None,task_modulation=1.,modulators=None):
   nonlocal active
   require(owner is loop and active is None and self.bridge.active is not None,'foreign/nested slab credit');p=sl._PREDICTIONS.get(owner);call=self.bridge.active;require(p is not None and p[0]is out and tuple(owner.token_ids)==ids and type(call.pos)is int and call.pos==len(call.prefix),'actual native teacher position');active=dict(target=int(target_token),position=call.pos,ticks=[f.tick_id for f in out.zone_event_frames],scores=p[2].detach().clone(),calls=0)
   try:
    result=old_learn(owner,out,target_token,token_ids,task_modulation,modulators);require(active['calls']==int(bool(result.get('updated'))),'native update count discrepancy');self.receipts.append(dict(target=active['target'],ticks=active['ticks'],position=active['position'],native_updated=bool(result.get('updated')),loss_status=result.get('loss_status'),local=active.get('local'),native=result));return result
   finally:active=None
  @torch.no_grad()
  def update(weights,features,error,gain,**kwargs):
   require(active is not None and active['calls']==0 and weights is loop.w_projector and tuple(loop.token_ids)==ids and kwargs.get('optimizer','sgd')=='sgd'and kwargs.get('weight_decay',0.)==0.,'unbound native slab writer');active['calls']+=1;x=features.detach().to(weights);scores=x@weights;require(torch.allclose(scores,active['scores'].to(scores),atol=2e-6,rtol=2e-6),'actual score reconstruction');y=loop.token_to_col[active['target']];norm=float(x.double().norm());budget=float(gain)*norm*float(error.double().norm());d,cert,state=direction(x,weights,error,float(gain),self.witnesses,self.mode);old=weights.detach().clone();rejected=False;actual_slack=None
   try:
    requested,applied=old_update(weights,d,error,gain,**kwargs)
    if state is not None:
     X,T,f,ok=state
     if bool(ok.any()):actual_slack=float((gaps(X@weights,T)[ok]-f[ok]).min())
    if float(applied)>budget+2e-6 or (self.mode in('slab_current_projection','slab_protected')and actual_slack is not None and actual_slack<-4e-6):weights.copy_(old);applied=0.;rejected=True
   except BaseException:weights.copy_(old);raise
   after=x@weights;cert.update(actual_norm=float(applied),requested_norm=float(requested),budget=budget,candidate_floor_slack=actual_slack,rounded_rejected=rejected);active['local']=dict(feature_sha=t_sha(x),pre_score_sha=t_sha(scores),post_score_sha=t_sha(after),target_col=y,pre_margin=float(gaps(scores[None,:],torch.tensor([y],device=scores.device))[0]),post_margin=float(gaps(after[None,:],torch.tensor([y],device=scores.device))[0]),certificate=cert);return requested,applied
  sl.SpikingLanguageLoop.learn=learn;sl._update_projector=update
  try:yield
  except BaseException:del self.receipts[mark:];raise
  finally:sl.SpikingLanguageLoop.learn=old_learn;sl._update_projector=old_update

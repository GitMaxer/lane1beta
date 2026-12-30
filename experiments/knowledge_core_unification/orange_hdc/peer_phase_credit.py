"""Actual Orange source-bound projection + exact Wave5 Blue phase error component.
No native inference rule, no answer logits, no default. Disposable synchronous scope.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import torch
import phase_error as peer
from phase_projected_credit import orthogonal_direction
from local_margin_credit import gaps
from native_flat_scope import require,t_sha
from ziwago.cortex import spiking_language as sl
PEER_SHA='11624e89e8e4245d946faf438112cbc56eda6ebe4343347154dcf93839082d61'

class PeerContrastCredit:
 def __init__(self,mode,bridge,witnesses):
  require(hashlib.sha256(Path(peer.__file__).read_bytes()).hexdigest()==PEER_SHA,'exact Wave5 phase component')
  require(mode in('phase_off','phase_on')and isinstance(witnesses,list)and len(witnesses)<=32,'bounded current witness span');self.mode=mode;self.bridge=bridge;self.witnesses=witnesses;self.receipts=[]
 @contextmanager
 def scope(self,loop,eos_id):
  require(loop.projector_optimizer=='sgd'and loop.projector_weight_decay==0. and loop.projector_updates_enabled,'actual native SGD')
  ids=tuple(loop.token_ids);eos=loop.token_to_col[eos_id];old_learn=sl.SpikingLanguageLoop.learn;old_update=sl._update_projector;active=None;mark=len(self.receipts)
  def learn(owner,out,target_token,token_ids=None,task_modulation=1.,modulators=None):
   nonlocal active
   require(owner is loop and active is None and self.bridge.active is not None,'foreign/nested native phase credit')
   pending=sl._PREDICTIONS.get(owner);call=self.bridge.active;require(pending is not None and pending[0]is out and tuple(owner.token_ids)==ids and type(call.pos)is int and call.pos==len(call.prefix),'actual native teacher position')
   role='STOP'if int(target_token)==eos_id else 'ONSET'if call.pos==0 else'CONTINUE';active=dict(target=int(target_token),position=call.pos,role=role,ticks=[f.tick_id for f in out.zone_event_frames],scores=pending[2].detach().clone(),calls=0)
   try:
    result=old_learn(owner,out,target_token,token_ids,task_modulation,modulators);require(active['calls']==int(bool(result.get('updated'))),'native update count discrepancy');self.receipts.append(dict(target=active['target'],ticks=active['ticks'],position=active['position'],role=role,native_updated=bool(result.get('updated')),loss_status=result.get('loss_status'),local=active.get('local'),native=result));return result
   finally:active=None
  @torch.no_grad()
  def update(weights,features,error,gain,**kwargs):
   require(active is not None and active['calls']==0 and weights is loop.w_projector and tuple(loop.token_ids)==ids and kwargs.get('optimizer','sgd')=='sgd' and kwargs.get('weight_decay',0.)==0.,'unbound native phase writer');active['calls']+=1
   x=features.detach().to(weights);scores=x@weights;require(torch.allclose(scores,active['scores'].to(scores),atol=2e-6,rtol=2e-6),'actual score reconstruction');y=loop.token_to_col[active['target']];norm=float(x.double().norm());budget=float(gain)*norm*float(error.double().norm());span=torch.stack([r['feature']for r in self.witnesses]).to(x)if self.witnesses else torch.empty((0,x.numel()),dtype=x.dtype,device=x.device);d,cert=orthogonal_direction(x,span)
   e=error;contrast=dict(modified=False,contrast_ratio=1.,native_norm=float(e.double().norm()),candidate_norm=float(e.double().norm()))
   if self.mode=='phase_on':e,contrast=peer.contrast(error,y,eos,active['role'])
   cert.update(phase_error=contrast,original_error_sha=t_sha(error),candidate_error_sha=t_sha(e),budget=budget,witness_count=len(span));requested=applied=move=0.;rejected=False
   if d is not None:
    read=(d*norm).to(x);require(float(read.double().norm())<=norm*(1+1e-6),'stock input norm bound');old=weights.detach().clone();before=span@weights if len(span)else None
    try:
     requested,applied=old_update(weights,read,e,gain,**kwargs);move=float((span@weights-before).abs().max())if before is not None else 0.
     if float(applied)>budget+2e-6 or move>4e-6:weights.copy_(old);applied=0.;rejected=True;move=float((span@weights-before).abs().max())if before is not None else 0.
    except BaseException:weights.copy_(old);raise
   after=x@weights;cert.update(actual_norm=float(applied),protected_score_move=move,rounded_rejected=rejected)
   active['local']=dict(feature_sha=t_sha(x),pre_score_sha=t_sha(scores),post_score_sha=t_sha(after),target_col=y,eos_col=eos,pre_margin=float(gaps(scores[None,:],torch.tensor([y],device=scores.device))[0]),post_margin=float(gaps(after[None,:],torch.tensor([y],device=scores.device))[0]),certificate=cert);return requested,applied
  sl.SpikingLanguageLoop.learn=learn;sl._update_projector=update
  try:yield
  except BaseException:del self.receipts[mark:];raise
  finally:sl.SpikingLanguageLoop.learn=old_learn;sl._update_projector=old_update

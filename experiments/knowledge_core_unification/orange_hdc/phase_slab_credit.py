"""Actual pending native phase error with source-current exact full-vocab slabs."""
from contextlib import contextmanager
from pathlib import Path
import hashlib,math
import torch
import phase_error as peer
from peer_slab_credit import direction,peer_pin
from local_margin_credit import gaps
from native_flat_scope import require,t_sha
from ziwago.cortex import spiking_language as sl
PEER_SHA='11624e89e8e4245d946faf438112cbc56eda6ebe4343347154dcf93839082d61'
MODES=('slab_only','phase_slab','sham_slab')

def errors(e,target,eos,role):
 require(hashlib.sha256(Path(peer.__file__).read_bytes()).hexdigest()==PEER_SHA,'exact Phase5 donor');p,cert=peer.contrast(e,target,eos,role)
 if role!='ONSET':return {'slab_only':e,'phase_slab':e,'sham_slab':e},dict(phase=cert,angle=0.,sham_angle=0.)
 n=float(e.double().norm());u=e.double()/n;v=p.double()/p.double().norm();c=float(torch.dot(u,v).clamp(-1,1));t=v-c*u;sn=float(t.norm());angle=math.atan2(sn,c)
 if sn<=1e-10:return {'slab_only':e,'phase_slab':p,'sham_slab':e},dict(phase=cert,angle=angle,sham_angle=0.)
 t=t/sn;z=None
 for i in range(min(16,len(e))):
  if i in(target,eos):continue
  q=torch.zeros_like(u);q[i]=1.;q=q-torch.dot(q,u)*u-torch.dot(q,t)*t
  if float(q.norm())>1e-8:z=q/q.norm();break
 require(z is not None,'matched angular sham tangent support');sh=(n*(c*u+sn*z)).float();vs=sh.double()/sh.double().norm();cs=float(torch.dot(vs,u).clamp(-1,1));ang=math.atan2(float((vs-cs*u).norm()),cs);require(abs(ang-angle)<=2e-6 and abs(float(sh.double().norm())-n)<=2e-6*n,'matched actual represented error angle/norm');return {'slab_only':e,'phase_slab':p,'sham_slab':sh},dict(phase=cert,angle=angle,sham_angle=ang,sham_norm=float(sh.double().norm()))

def matched_direction(x,W,e,gain,witnesses,target,eos,role,mode):
 peer_pin();require(mode in MODES,'fixed source credit arm');es,meta=errors(e,target,eos,role);ds={};cert={};states={}
 for k in MODES:ds[k],cert[k],states[k]=direction(x,W,es[k],gain,witnesses,'slab_protected')
 norms={k:float(v.double().norm())for k,v in ds.items()};common=min(norms.values());d=ds[mode]*(common/max(norms[mode],1e-30));require(float(d.double().norm())<=common*(1+1e-6),'common feasible stock input norm');return d,es[mode],states[mode],dict(error_geometry=meta,direction_certificates=cert,raw_direction_norms=norms,common_direction_norm=common,candidate_direction_norm=float(d.double().norm()),error_shas={k:t_sha(v)for k,v in es.items()})

class PhaseSlabCredit:
 def __init__(self,mode,bridge,witnesses):require(mode in MODES and type(witnesses)is list and len(witnesses)<=32,'bounded current actual source witnesses');self.mode=mode;self.bridge=bridge;self.witnesses=witnesses;self.receipts=[]
 @contextmanager
 def scope(self,loop,eos_id):
  require(loop.projector_optimizer=='sgd'and loop.projector_weight_decay==0. and loop.projector_updates_enabled,'actual native SGD');ids=tuple(loop.token_ids);eos=loop.token_to_col[eos_id];old_learn=sl.SpikingLanguageLoop.learn;old_update=sl._update_projector;active=None;mark=len(self.receipts)
  def learn(owner,out,target_token,token_ids=None,task_modulation=1.,modulators=None):
   nonlocal active
   require(owner is loop and active is None and self.bridge.active is not None,'foreign/nested phase slab credit');p=sl._PREDICTIONS.get(owner);call=self.bridge.active;require(p is not None and p[0]is out and tuple(owner.token_ids)==ids and type(call.pos)is int and call.pos==len(call.prefix),'actual native teacher position');role='STOP'if int(target_token)==eos_id else 'ONSET'if call.pos==0 else'CONTINUE';active=dict(target=int(target_token),role=role,position=call.pos,ticks=[f.tick_id for f in out.zone_event_frames],scores=p[2].detach().clone(),calls=0)
   try:
    result=old_learn(owner,out,target_token,token_ids,task_modulation,modulators);require(active['calls']==int(bool(result.get('updated'))),'native update count discrepancy');self.receipts.append(dict(target=active['target'],ticks=active['ticks'],position=active['position'],role=role,native_updated=bool(result.get('updated')),loss_status=result.get('loss_status'),local=active.get('local'),native=result));return result
   finally:active=None
  @torch.no_grad()
  def update(weights,features,error,gain,**kwargs):
   require(active is not None and active['calls']==0 and weights is loop.w_projector and tuple(loop.token_ids)==ids and kwargs.get('optimizer','sgd')=='sgd'and kwargs.get('weight_decay',0.)==0.,'unbound native phase slab writer');active['calls']+=1;x=features.detach().to(weights);scores=x@weights;require(torch.allclose(scores,active['scores'].to(scores),atol=2e-6,rtol=2e-6),'actual score reconstruction');y=loop.token_to_col[active['target']];norm=float(x.double().norm());budget=float(gain)*norm*float(error.double().norm());d,e,state,cert=matched_direction(x,weights,error,float(gain),self.witnesses,y,eos,active['role'],self.mode);old=weights.detach().clone();actual_slack=None;rejected=False
   try:
    requested,applied=old_update(weights,d,e,gain,**kwargs)
    if state is not None:
     X,T,f,ok=state
     if bool(ok.any()):actual_slack=float((gaps(X@weights,T)[ok]-f[ok]).min())
    if float(applied)>budget+2e-6 or (actual_slack is not None and actual_slack<-4e-6):weights.copy_(old);applied=0.;rejected=True
   except BaseException:weights.copy_(old);raise
   after=x@weights;cert.update(actual_norm=float(applied),requested_norm=float(requested),budget=budget,candidate_floor_slack=actual_slack,rounded_rejected=rejected);active['local']=dict(feature_sha=t_sha(x),pre_score_sha=t_sha(scores),post_score_sha=t_sha(after),target_col=y,eos_col=eos,pre_margin=float(gaps(scores[None,:],torch.tensor([y],device=scores.device))[0]),post_margin=float(gaps(after[None,:],torch.tensor([y],device=scores.device))[0]),certificate=cert);return requested,applied
  sl.SpikingLanguageLoop.learn=learn;sl._update_projector=update
  try:yield
  except BaseException:del self.receipts[mark:];raise
  finally:sl.SpikingLanguageLoop.learn=old_learn;sl._update_projector=old_update

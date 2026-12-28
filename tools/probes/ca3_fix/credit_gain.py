"""Native receipt-bound STOP gating and bounded content gain compensation."""
import sys,runpy,functools,json
from pathlib import Path
import torch
import ziwago.cortex.spiking_language as sl
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256 as sha
arm=sys.argv.pop(1); assert arm in ('control','norm-comp','same-read-comp')
path=Path(sys.argv.pop(1));candidate=Path(sys.argv.pop(1));f=path.open('x')
scope={'wave':None,'source_pair':None,'skip_W':False,'content_gain':False,'full_norm':None,'factor':1.0}
def emit(stage,**kw):
 print(json.dumps({'stage':stage,'arm':arm,'wave':scope['wave'],**kw},allow_nan=False),file=f,flush=True)
def score_metrics(scores,target_col,eos_col,ids):
 x=scores.detach().double().flatten()
 assert len(x)==len(ids) and torch.isfinite(x).all()
 p=torch.softmax(x,0);best=int(x.argmax());not_target=x.clone();not_target[target_col]=-torch.inf
 best_other=int(not_target.argmax());not_eos=x.clone();not_eos[eos_col]=-torch.inf
 c=x[target_col];e=x[eos_col]
 return {'score_sha':sha(scores),'argmax_id':int(ids[best]),'target_id':int(ids[target_col]),'target_rank':1+int((x>c).sum()),'target_margin':float(c-not_target[best_other]),'target_score':float(c),'target_prob':float(p[target_col]),'eos_score':float(e),'eos_prob':float(p[eos_col]),'eos_rank':1+int((x>e).sum()),'eos_minus_best_non_eos':float(e-not_eos.max()),'target_minus_eos':float(c-e),'ce_target_error':1-float(p[target_col]),'ce_eos_error':(1.0 if target_col==eos_col else 0.0)-float(p[eos_col])}
ot=Flat.train_wave_with_neuromodulator_reward
@functools.wraps(ot)
def train(self,pairs,wave_idx=1,*args,**kw):
 assert scope['wave'] is None
 scope['wave']=int(wave_idx);scope['eos']=int(self.eos_token_id);scope['clock']=self.chemistry
 try:return ot(self,pairs,wave_idx,*args,**kw)
 finally:scope['wave']=None
ol=sl.SpikingLanguageLoop.learn
@functools.wraps(ol)
def learn(self,cortical_out,target_token,*args,**kwargs):
 if scope['wave'] is None:return ol(self,cortical_out,target_token,*args,**kwargs)
 fr=sys._getframe(1)
 while fr and fr.f_code.co_name!='_train_wave_with_neuromodulator_reward':fr=fr.f_back
 loc=fr.f_locals if fr else {}
 ids=list(self.token_ids);target=int(target_token);eos=scope['eos'];target_col=self.token_to_col[target];eos_col=self.token_to_col[eos]
 receipt=sl._PREDICTIONS.get(self)
 bound=receipt is not None and receipt[0] is cortical_out
 available=bool(self.last_spike_nonzero)
 prior=None;read=None;before_calc=None
 if available and bound:
  native_scores=receipt[2]
  prior=score_metrics(native_scores,target_col,eos_col,ids)
  if scope['wave']>=4:
   read=self.decoder_input(self.last_features).detach().clone()
   before_calc=(read.to(self.w_projector)@self.w_projector).detach()
   prior['frozen_read_calc_max_abs_error']=float((before_calc-native_scores.to(before_calc)).abs().max())
 pre_tick=int(scope['clock'].tick)
 # Fixed training-only gate, based on the actual native pre-learn receipt, not a heldout or inference decision.
 stop_redundant=(scope['wave']>=4 and target==eos and available and bound and prior is not None and prior['argmax_id']==eos)
 scope['skip_W']=bool(stop_redundant)
 scope['content_gain']=bool(scope['wave']>=4 and target!=eos and available and bound and read is not None)
 scope['full_norm']=float(read.norm()) if read is not None else None
 scope['factor']=1.0
 skipped=scope['skip_W']
 try:res=ol(self,cortical_out,target_token,*args,**kwargs)
 finally:scope['skip_W']=False;scope['content_gain']=False
 post=None
 if read is not None and res.get('updated'):
  after=(read.to(self.w_projector)@self.w_projector).detach()
  post=score_metrics(after,target_col,eos_col,ids)
  post['target_score_delta']=float(after[target_col]-before_calc[target_col]);post['eos_score_delta']=float(after[eos_col]-before_calc[eos_col])
  post['target_margin_delta']=post['target_margin']-prior['target_margin']
 emit('learn',pair_index=loc.get('pair_index'),position=loc.get('pos'),prompt_ids=list(loc.get('s_ids',[])),target=target,kind='EOS'if target==eos else 'content',native_eventful=available,receipt_bound=bound,redundant_STOP=bool(stop_redundant),W_skip_redundant_STOP=skipped,content_gain_factor=scope['factor'],full_read_norm=scope['full_norm'],prior=prior,detached_post_same_read=post,actual_updated=bool(res.get('updated')),loss=res.get('loss'),loss_status=res.get('loss_status'),actual_W_delta=res.get('readout_applied_delta_norm'),raw_W_delta=res.get('readout_update_norm'),tick_before=pre_tick,tick_after=int(scope['clock'].tick),frame_ticks=[int(x.tick_id)for x in cortical_out.zone_event_frames])
 return res
ou=sl._update_projector
@functools.wraps(ou)
def stop_gate(weights,features,error,gain,**kw):
 if scope['skip_W']:
  return 0.0,0.0
 factor=1.0
 if scope['content_gain'] and arm!='control':
  # This hook receives the already projected feature from candidate_nested.
  rn=float(features.norm());fn=scope['full_norm']
  if rn>0 and fn>0:
   factor=min(4.0,max(1.0,(fn/rn)**(1 if arm=='norm-comp' else 2)))
 scope['factor']=factor
 return ou(weights,features,error,gain*factor,**kw)
sl._update_projector=stop_gate
Flat.train_wave_with_neuromodulator_reward=train;sl.SpikingLanguageLoop.learn=learn
sys.argv=[str(candidate),'project_freeze',*sys.argv[1:]]
try:runpy.run_path(str(candidate),run_name='__main__')
finally:f.close();Flat.train_wave_with_neuromodulator_reward=ot;sl.SpikingLanguageLoop.learn=ol;sl._update_projector=ou

"""Fixed train-only native-read span augmentation and exact detached W/read audit."""
import functools,sys,json
import torch
import ziwago.cortex.spiking_language as sl
from ziwago.organism.trainer_handoff import data_sha256 as sha
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from projector_guard import build_basis,residual,audit_scores
arm='teacher-only'
scope={'wave':None,'receipt':None}
teacher=[];spans={};before_scores={};train_reads=[]
output=None
def log(stage,**kw):
 print(json.dumps({'stage':stage,'arm':arm,'wave':scope['wave'],**kw},allow_nan=False),file=output,flush=True)
def metrics(x,t):
 v=x.detach().double();o=v.clone();o[t]=-torch.inf
 return {'sha':sha(x),'winner':int(v.argmax()),'target':int(t),'rank':1+int((v>v[t]).sum()),'margin':float(v[t]-o.max())}
def setup(W,rows):
 assert len(spans)==0 and len(teacher)>0
 for row in rows:
  if row['family']!='A' or row['split']!='train':continue
  assert row['exact_eos'] and len(row['distributions'])==2
  for d in row['distributions']:
   assert d['eventful']
   x=torch.tensor(d['read']['values'],dtype=W.dtype)
   assert sha(x)==d['read']['sha'] and sha(x@W)==d['score_sha']
   train_reads.append(x)
   log('native_train_reference',case=row['case_id'],position=d['position'],prefix=d['prefix'],read_sha=sha(x),score_sha=d['score_sha'])
 assert len(train_reads)==8
 for name,xx in [('teacher-only',teacher),('teacher+native-train-read',teacher+train_reads)]:
  q,s=build_basis(xx);spans[name]=q;before_scores[name]=audit_scores(W,q)
  log('basis',basis_name=name,teacher_count=len(teacher),native_train_count=len(xx)-len(teacher),rank=q.shape[1],sha=sha(q),singular=s.tolist(),scores_sha=sha(before_scores[name]))
def select(name):
 assert name in spans
def rep(core):
 l=core.spiking_language_loop;m=core.moe_cortex.synaptic_mesh
 return {'E':sha(l.mesh_vector_encoder),'T':sha(l.temporal_encoder),'mesh':sha((m.zone_connection_weights,m.recurrent_connection_weights)),'router':sha(core.moe_cortex.w_router)}
def install(out):
 global output;output=out
 original=sl._update_projector;ol=sl.SpikingLanguageLoop.learn;ot=Flat.train_wave_with_neuromodulator_reward
 @functools.wraps(ot)
 def train(self,pairs,wave_idx=1,*args,**kw):
  assert scope['wave'] is None
  scope['wave']=int(wave_idx);scope['eos']=self.eos_token_id
  l=self.spiking_language_loop;old_flags=(l.representation_updates_enabled,l.mesh_synapse_updates_enabled)
  pre=rep(self)if wave_idx>=4 else None
  if wave_idx>=4:l.representation_updates_enabled=False;l.mesh_synapse_updates_enabled=False
  try:
   result=ot(self,pairs,wave_idx,*args,**kw)
   if wave_idx>=4:
    actual={}
    for name,q in spans.items():
     after=audit_scores(l.w_projector,q);delta=after-before_scores[name]
     actual[name]={'l2':float(delta.norm()),'max_abs':float(delta.abs().max()),'sha':sha(after)}
    log('span_audit',drift=actual,representation_before=pre,representation_after=rep(self),representation_exact=pre==rep(self))
   return result
  finally:
   l.representation_updates_enabled,l.mesh_synapse_updates_enabled=old_flags
   scope['wave']=None
 @functools.wraps(ol)
 def learn(self,cortical_out,target_token,*args,**kw):
  if scope['wave'] is None or scope['wave']<=3:return ol(self,cortical_out,target_token,*args,**kw)
  fr=sys._getframe(1)
  while fr is not None and fr.f_code.co_name!='_train_wave_with_neuromodulator_reward':fr=fr.f_back
  assert fr is not None
  loc=fr.f_locals;prefix=list(loc['prefix']);target=int(target_token);eos=int(scope['eos'])
  assert (target!=eos and len(prefix)==0) or (target==eos and len(prefix)==1)
  receipt=sl._PREDICTIONS.get(self);bound=receipt is not None and receipt[0] is cortical_out
  assert bound
  assert self.token_ids==list(range(50257))
  eventful=bool(self.last_spike_nonzero);p=None;read=None
  if eventful:
   scores=receipt[2].detach();read=self.decoder_input(self.last_features).detach().clone()
   old=(read.to(self.w_projector)@self.w_projector).detach()
   assert torch.equal(old,scores)
   e=-torch.softmax(scores,0);e[target]+=1
   p=metrics(scores,target)
   scope['receipt']={'W':self.w_projector,'read':read,'native_error':e,'skip':target==eos and p['winner']==eos,'content':target!=eos,'change':None}
  try:
   res=ol(self,cortical_out,target_token,*args,**kw);rr=scope['receipt'];change=rr['change']if rr else None
   if res['updated']:assert eventful and change is not None
   post=metrics((read.to(self.w_projector)@self.w_projector).detach(),target)if res['updated']else None
   if change is not None:assert change['applied']==res['readout_applied_delta_norm']
   log('learn',target=target,prefix=prefix,role='STOP'if target==eos else 'CONTINUE',pair_index=loc.get('pair_index'),eventful=eventful,bound=bound,updated=bool(res['updated']),pre=p,post_same_read=post,change=change,frames=[int(f.tick_id)for f in cortical_out.zone_event_frames])
   return res
  finally:scope['receipt']=None
 @functools.wraps(original)
 def update(weights,features,error,gain,**kw):
  if scope['wave'] is None:return original(weights,features,error,gain,**kw)
  if scope['wave']<=3:
   teacher.append(features.detach().clone().cpu())
   return original(weights,features,error,gain,**kw)
  rr=scope['receipt'];assert rr is not None
  assert weights is rr['W'] and torch.equal(features,rr['read']) and torch.equal(error,rr['native_error'].to(error))
  assert rr['change'] is None and kw.get('optimizer','sgd')=='sgd' and kw.get('weight_decay',0.)==0.
  q=spans[arm];v=residual(features,q)
  fn=float(features.norm());rn=float(v.norm());factor=1.0
  if rr['content'] and rn>0 and fn>0:factor=min(4.,max(1.,(fn/rn)**2))
  result=(0.,0.)if rr['skip']else original(weights,v,error,gain*factor,**kw)
  rr['change']={'skip':rr['skip'],'original_norm':fn,'residual_norm':rn,'factor':factor,'native_gain':float(gain),'error_norm':float(error.norm()),'old_basis_residual_norm':float((q.T@v.double().cpu()).norm()),'raw':float(result[0]),'applied':float(result[1])}
  return result
 sl._update_projector=update;sl.SpikingLanguageLoop.learn=learn;Flat.train_wave_with_neuromodulator_reward=train
 return lambda:(setattr(sl,'_update_projector',original),setattr(sl.SpikingLanguageLoop,'learn',ol),setattr(Flat,'train_wave_with_neuromodulator_reward',ot))
def cross(w0,w1,r0,r1,label,emit):
 for a,b in zip(r0,r1):
  assert a['case_id']==b['case_id'];pa=a['distributions'][0];pb=b['distributions'][0]
  if not (pa['eventful'] and pb['eventful'] and pa['prefix']==pb['prefix']==[]):
   emit({'stage':'cross','arm':arm,'label':label,'case':a['case_id'],'status':'abstain_unavailable'});continue
  x=torch.tensor(pa['read']['values'],dtype=w0.dtype);y=torch.tensor(pb['read']['values'],dtype=w0.dtype);t=int(a['target'])
  s00=x@w0;s11=y@w1
  q00=sha(s00)==pa['score_sha'];q11=sha(s11)==pb['score_sha'];score=None;geometry=None
  if q00 and q11:
   score={'Wpre_Rpre':metrics(s00,t),'Wpre_Rpost':metrics(y@w0,t),'Wpost_Rpre':metrics(x@w1,t),'Wpost_Rpost':metrics(s11,t)}
   other=s11.clone();other[t]=-torch.inf;foil=int(other.argmax())
   dw=(w1[:,t].double()-w0[:,t].double())-(w1[:,foil].double()-w0[:,foil].double())
   geometry={}
   for name,q in spans.items():
    def decomp(r):
     d=r.double();p=q@(q.T@d);z=d-p
     return {'residual_fraction':float(z.norm()/d.norm()),'W_margin_delta_parallel':float(p@dw),'W_margin_delta_residual':float(z@dw),'W_margin_delta_total':float(d@dw)}
    geometry[name]={'pre':decomp(x),'post':decomp(y)}
  emit({'stage':'cross','arm':arm,'label':label,'case':a['case_id'],'status':'qualified'if score else 'abstain_hash_mismatch','native_pre_exact':q00,'native_post_exact':q11,'read_cos':float(torch.nn.functional.cosine_similarity(x,y,dim=0)), 'scores':score,'geometry':geometry,'foil':foil if score else None})

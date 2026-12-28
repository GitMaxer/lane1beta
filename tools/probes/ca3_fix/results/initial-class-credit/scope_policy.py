"""Fixed train-only native-read span augmentation and exact detached W/read audit."""
import functools,sys,json
import torch.nn.functional as F
from ziwago.core.dendrite import DendriticTree
from ziwago.cognition.language.speech_trace import grounded_zone_trace
import torch
import ziwago.cortex.spiking_language as sl
from ziwago.organism.trainer_handoff import data_sha256 as sha
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from projector_guard import build_basis,residual,audit_scores
arm='control'
eval_scope=None
ablation={}
ablations={
 'readout-off':{'readout_basal':True,'readout_core':True,'readout_swr':True,'readout_bank':True},
 'hippo-off':{'hippo_pool':True},
 'ca3-off':{'ca3':True},
}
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
 assert name in ('control','no-dendritic','no-hippo')
def rep(core):
 l=core.spiking_language_loop;m=core.moe_cortex.synaptic_mesh
 return {'E':sha(l.mesh_vector_encoder),'T':sha(l.temporal_encoder),'mesh':sha((m.zone_connection_weights,m.recurrent_connection_weights)),'router':sha(core.moe_cortex.w_router)}
def install(out):
 global output;output=out
 original=sl._update_projector;ol=sl.SpikingLanguageLoop.learn;ot=Flat.train_wave_with_neuromodulator_reward;og=DendriticTree.learn_apical_gate;ox=Flat._transmit_temporal_vector
 @functools.wraps(ox)
 def transmit(self,vector,*args,**kw):
  fr=sys._getframe(1)
  result=ox(self,vector,*args,**kw)
  if eval_scope is not None and fr.f_code.co_name=='_language_token_components' and 'mesh_state'in fr.f_locals:
   z=fr.f_locals;assert int(z['pos'])==0 and list(z['prefix'])==[] and torch.equal(vector,z['mesh_state'])
   sources={k:z[k].detach().clone()for k in ('syntax_query','readout_context','episodic_context','tdr_context','apical_context')}
   base=[sources['syntax_query']]+[sources[k]for k in ('readout_context','episodic_context','tdr_context')if float(sources[k].norm())>0.]
   reconstructed=F.normalize(torch.stack([F.normalize(v,p=2,dim=0)for v in base],dim=0).sum(0)+sources['apical_context'],p=2,dim=0)
   log('cue_receipt',label=eval_scope[0],case=eval_scope[1],ablation=dict(ablation),qualified=torch.equal(reconstructed,z['mesh_state']),sources={k:{'sha':sha(v),'values':v.cpu().tolist(),'norm':float(v.norm())}for k,v in sources.items()},mesh_sha=sha(vector),mesh_state=vector.detach().cpu().tolist(),transmitted_sha=sha(result),transmitted=result.detach().cpu().tolist())
  return result
 Flat._transmit_temporal_vector=transmit
 @functools.wraps(og)
 def gate(self,*args,**kw):
  if scope['wave'] is not None and scope['wave']>=4:
   scope['gate_calls']+=1
   if arm in ('gate-freeze','both-freeze'):
    scope['gate_inhibited']+=1
    assert 'f_mod' in kw
    kw['f_mod']=0.0
  return og(self,*args,**kw)
 DendriticTree.learn_apical_gate=gate
 @functools.wraps(ot)
 def train(self,pairs,wave_idx=1,*args,**kw):
  assert scope['wave'] is None
  scope['wave']=int(wave_idx);scope['eos']=self.eos_token_id
  l=self.spiking_language_loop;old_flags=(l.representation_updates_enabled,l.mesh_synapse_updates_enabled)
  pre=rep(self)if wave_idx>=4 else None
  colbefore=column_weights(self)if wave_idx>=4 else None
  scopes=[]
  scope['gate_calls']=0;scope['gate_inhibited']=0
  if wave_idx>=4:
   l.representation_updates_enabled=False;l.mesh_synapse_updates_enabled=False
   if arm in ('local-freeze','both-freeze'):
    for column in self.moe_cortex.columns:
     scopes.append((column,'freeze_internal_warmup',column.freeze_internal_warmup));column.freeze_internal_warmup=True
     for syn in (column.w_ff,column.w_fb,column.w_rec):
      scopes.append((syn,'learning_enabled',syn.learning_enabled));syn.learning_enabled=False
  try:
   result=ot(self,pairs,wave_idx,*args,**kw)
   if wave_idx>=4:
    actual={}
    for name,q in spans.items():
     after=audit_scores(l.w_projector,q);delta=after-before_scores[name]
     actual[name]={'l2':float(delta.norm()),'max_abs':float(delta.abs().max()),'sha':sha(after)}
    log('span_audit',drift=actual,representation_before=pre,representation_after=rep(self),representation_exact=pre==rep(self))
    colafter=column_weights(self);log('local_weight_audit',before=colbefore,after=colafter,exact={k:colbefore[k]==colafter[k]for k in colbefore},gate_calls=scope['gate_calls'],gate_inhibited=scope['gate_inhibited'])
   return result
  finally:
   for obj,name,prior in scopes:setattr(obj,name,prior)
   l.representation_updates_enabled,l.mesh_synapse_updates_enabled=old_flags
   scope['wave']=None
 @functools.wraps(ol)
 def learn(self,cortical_out,target_token,*args,**kw):
  if scope['wave'] is None:return ol(self,cortical_out,target_token,*args,**kw)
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
   tan,red=25706,2266
   p['tan_score']=float(scores[tan]);p['red_score']=float(scores[red]);p['eos_score']=float(scores[eos]);p['tan_minus_red']=float(scores[tan]-scores[red])
   p['read_sha']=sha(read);p['read_values']=read.cpu().tolist()
   scope['receipt']={'W':self.w_projector,'read':read,'native_error':e,'skip':target==eos and p['winner']==eos,'content':target!=eos,'change':None}
  try:
   res=ol(self,cortical_out,target_token,*args,**kw);rr=scope['receipt'];change=rr['change']if rr else None
   if res['updated']:assert eventful and change is not None
   post=metrics((read.to(self.w_projector)@self.w_projector).detach(),target)if res['updated']else None
   if change is not None:assert change['applied']==res['readout_applied_delta_norm']
   if post is not None:
    scores_post=read.to(self.w_projector)@self.w_projector
    post['tan_score']=float(scores_post[25706]);post['red_score']=float(scores_post[2266]);post['eos_score']=float(scores_post[eos]);post['tan_minus_red']=float(scores_post[25706]-scores_post[2266])
   log('learn',target=target,prefix=prefix,role='STOP'if target==eos else 'CONTINUE',pair_index=loc.get('pair_index'),prompt_ids=list(loc.get('s_ids',[])),eventful=eventful,bound=bound,updated=bool(res['updated']),pre=p,post_same_read=post,change=change,frames=[int(f.tick_id)for f in cortical_out.zone_event_frames])
   return res
  finally:scope['receipt']=None
 @functools.wraps(original)
 def update(weights,features,error,gain,**kw):
  if scope['wave'] is None:return original(weights,features,error,gain,**kw)
  if scope['wave']<=3:
   rr=scope['receipt'];assert rr is not None and weights is rr['W'] and torch.equal(features,rr['read']) and torch.equal(error,rr['native_error'].to(error))
   before=weights[:,[25706,2266,50256]].detach().clone()
   result=original(weights,features,error,gain,**kw)
   delta=weights[:,[25706,2266,50256]]-before
   rr['change']={'raw':float(result[0]),'applied':float(result[1]),'native_gain':float(gain),'feature_norm':float(features.norm()),'error_norm':float(error.norm()),'tan_red_eos_delta_norms':delta.norm(dim=0).tolist(),'tan_red_eos_signed_read_delta':(features@delta).tolist(),'tan_minus_red_delta_norm':float((delta[:,0]-delta[:,1]).norm()),'actual_delta_sha':sha(delta),'actual_delta_values':delta.cpu().tolist()}
   return result
  rr=scope['receipt'];assert rr is not None
  assert weights is rr['W'] and torch.equal(features,rr['read']) and torch.equal(error,rr['native_error'].to(error))
  assert rr['change'] is None and kw.get('optimizer','sgd')=='sgd' and kw.get('weight_decay',0.)==0.
  q=spans['teacher-only'];v=residual(features,q)
  fn=float(features.norm());rn=float(v.norm());factor=1.0
  if rr['content'] and rn>0 and fn>0:factor=min(4.,max(1.,(fn/rn)**2))
  result=(0.,0.)if rr['skip']else original(weights,v,error,gain*factor,**kw)
  rr['change']={'skip':rr['skip'],'original_norm':fn,'residual_norm':rn,'factor':factor,'native_gain':float(gain),'error_norm':float(error.norm()),'old_basis_residual_norm':float((q.T@v.double().cpu()).norm()),'raw':float(result[0]),'applied':float(result[1])}
  return result
 sl._update_projector=update;sl.SpikingLanguageLoop.learn=learn;Flat.train_wave_with_neuromodulator_reward=train
 return lambda:(setattr(sl,'_update_projector',original),setattr(sl.SpikingLanguageLoop,'learn',ol),setattr(Flat,'train_wave_with_neuromodulator_reward',ot),setattr(DendriticTree,'learn_apical_gate',og),setattr(Flat,'_transmit_temporal_vector',ox))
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

def column_weights(core):
 cols=core.moe_cortex.columns
 return {k:sha(tuple(vals))for k,vals in {
  'FF_slow_fast':[x for c in cols for x in (c.w_ff.w_slow,c.w_ff.w_fast)],
  'FB_slow_fast':[x for c in cols for x in (c.w_fb.w_slow,c.w_fb.w_fast)],
  'REC_slow_fast':[x for c in cols for x in (c.w_rec.w_slow,c.w_rec.w_fast)],
  'PV_SST':[x for c in cols for x in (c.w_pv_in,c.w_sst_in)],
  'dendrite_basal':[x for c in cols for x in (c.dendrite.w_syn,c.dendrite.alpha,c.dendrite.w_branch_cascade)],
  'apical_gate':[c.dendrite.w_apical_gate for c in cols]
 }.items()}

def observe(label,case,co,loop):
 fs=tuple(co.zone_event_frames);n=loop.moe_cortex.n_columns
 assert co.language_onset is True
 mass=[];aff=[];counts=[];ticks=[]
 for f in fs:
  a=f.mesh_activity;src=f.mesh_final_source;ff=f.zone_afferents
  z=a.new_zeros(n);z.scatter_add_(0,src[0].long().clamp_min(0),a[0]*(src[0]>=0))
  mass.append(z.detach().cpu().tolist());aff.append(ff[:,0,:].detach().cpu().tolist());counts.append([(src[0]==i).sum().item()for i in range(n)]);ticks.append(int(f.tick_id))
 field=grounded_zone_trace(fs,n_zones=n,width=64,bins=loop.temporal_bins,expected_population=loop.mesh_population_size)
 u=F.normalize(field.sum(dim=(0,1)),dim=0)
 live=bool(loop.last_spike_nonzero);native=loop.last_features[:64]
 exact=torch.equal(u,native)if live else bool(native.count_nonzero()==0)
 log('source_receipt',label=label,case=case,eventful=live,qualified=bool(exact),ticks=ticks,mass=mass,afferents=aff,winner_counts=counts,u_sha=sha(u),native_u_sha=sha(native),native_u=native.detach().cpu().tolist())

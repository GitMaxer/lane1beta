"""Actual calibrated k-axis receptor source transport, no answer carrier."""
import argparse,functools,inspect,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.neuron import USNeuronPool
ARMS=('zero','offset','learned','cyclic','mixed')
def arr(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
def h(v):return sha256(np.asarray(v,dtype='<f4').tobytes()).hexdigest()
def factor_ccgp(rows,key,K):
 out=[]
 for axis in range(K):
  other=[i for i in range(K)if i!=axis];contexts=sorted({tuple(r['label'][i]for i in other)for r in rows if r['group']=='fit'})
  total=correct=0;cells=[]
  for ctx in contexts:
   fit=[r for r in rows if r['group']=='fit' and tuple(r['label'][i]for i in other)==ctx and r[key]is not None and np.linalg.norm(r[key])>1e-12]
   test=[r for r in rows if r['group']=='held' and tuple(r['label'][i]for i in other)!=ctx];labels=np.array([r['label'][axis]for r in fit]);cc=0
   if set(labels)=={0,1}:
    X=np.stack([r[key]/np.linalg.norm(r[key])for r in fit]);Y=np.eye(2)[labels];W=X.T@np.linalg.solve(X@X.T+.1*np.eye(len(X)),Y)
    for r in test:
     v=r[key]
     if v is not None and np.linalg.norm(v)>1e-12:
      q=(v/np.linalg.norm(v))@W;cc+=int(abs(q[0]-q[1])>1e-10 and int(q.argmax())==r['label'][axis])
   correct+=cc;total+=len(test);cells.append(dict(context=ctx,correct=cc,n=len(test)))
  out.append(dict(axis=axis,correct=correct,n=total,contexts=cells))
 return out
def run(core,torch,checkpoint,planfile,seed,arm):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random']if 'random'in obj else obj['python'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 sp=json.loads(planfile.read_text())['result'];assert sp['pin']==pin and sp['gate'];p=sp['plan'];theta=np.array(sp['source_theta']);mu=np.array(sp['source_mu']);D=np.array(p['drive']);cells=np.array(p['cells']);K=len(cells);assert K in (3,4) and theta.shape==(64,K) and D.shape==(K,K);offset=np.zeros(128,dtype=np.float32);offset[cells]=np.array(p['offsets'])
 if arm=='zero':offset.fill(0)
 rng=np.random.default_rng(320);Q=np.linalg.qr(rng.normal(size=(K,K)))[0]
 restore();w0=data_sha256(core.spiking_language_loop.w_projector);op=data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights));cls=type(core);colcls=type(core.moe_cortex.columns[0]);step0=colcls.step;dist0=cls._language_token_distribution;neuron0=USNeuronPool.step;csig=inspect.signature(step0);nsig=inspect.signature(neuron0);zone_map={};poolmap={};onset=False;active=None;r0=None;drive=None;records=[];margins=[];ticks=0
 pstrip=" .,!?;:'()[]{}"+chr(34);ach_stop={'the','a','an','to','of','in','on','is','are','was','were','and','or','for','with','that','this','it','do','can','you','what','how','why','where','when','who','tell','me','about'}
 def residual(text):
  ids=core.clause_content_ids(core.encode_text(text)) or core.encode_text(text)
  def analog(n):
   vs=[]
   for j,i in enumerate(ids):
    w=core.decode_token(i).strip(pstrip).lower();gain=3.5*(1+.15*j/max(1,len(ids))) if len(w)>=n and w not in ach_stop else .25;vs.append(core.get_vec64(i)*gain)
   return torch.nn.functional.normalize(torch.stack(vs).sum(0),dim=0)
  return analog(3)-analog(4)
 def coordinate(text):
  v=arr(torch.nn.functional.normalize(torch.stack([core.get_vec64(i)for i in core.encode_text(text)]).sum(0),dim=0));return np.clip((v-mu)@theta,-1.,1.)
 @functools.wraps(step0)
 def colstep(self,*args,**kw):
  if not onset or zone_map.get(id(self))!=1:return step0(self,*args,**kw)
  b=csig.bind(self,*args,**kw);b.apply_defaults();assert b.arguments['learn'] is False;x=b.arguments['x_ff'];scale=x.norm(dim=-1,keepdim=True);b.arguments['x_ff']=torch.nn.functional.normalize(x+r0.to(x)*scale,dim=-1)*scale;return step0(*b.args,**b.kwargs)
 @functools.wraps(neuron0)
 def neuron(self,*args,**kw):
  if not onset or poolmap.get(id(self))!=1:return neuron0(self,*args,**kw)
  b=nsig.bind(self,*args,**kw);b.apply_defaults();g=b.arguments['g_ampa'];b.arguments['experimental_local_vth_offset']=torch.as_tensor(offset,dtype=g.dtype,device=g.device).reshape(1,-1);fac=torch.ones_like(g)
  for j,c in enumerate(cells):fac[:,c]=1.+float(drive[j])
  b.arguments['g_ampa']=g*fac
  refr=self.refr.detach().clone()>0;out=neuron0(*b.args,**b.kwargs);down=self.down_phase_mask if getattr(self,'enable_elif_metabolic_gate',False)else torch.zeros_like(refr,dtype=torch.bool);m=arr(out.v_s_pre_reset-out.theta_eff)
  margins.append(dict(source=active['source'],margin=m[cells].tolist(),eligible=(arr(~(refr|down))[cells]>0).tolist(),actual_bits=(arr(out.s)[cells]>0).astype(int).tolist(),g_before=arr(g)[cells].tolist(),g_after=arr(g*fac)[cells].tolist()))
  return out
 @functools.wraps(dist0)
 def dist(self,q,prefix,pos,*args,**kw):
  nonlocal onset,r0,drive
  onset=self is core and active is not None and int(pos)==0
  if onset:
   r0=residual(active['text']);z=coordinate(active['text']);mix=z.copy()
   if arm=='cyclic':mix=np.roll(z,1)
   elif arm=='mixed':mix=Q@z
   drive=D@mix if arm in ('learned','cyclic','mixed')else np.zeros(K);drive/=max(1.,float(np.max(np.abs(drive)))/.15)
   active['coordinate']=z.tolist();active['drive']=drive.tolist()
  try:ret=dist0(self,q,prefix,pos,*args,**kw)
  finally:onset=False;r0=None
  if self is core and active is not None and int(pos)==0:
   ids,logits,out,l5=ret;assert len(ids)==len(logits)==50257;frames=tuple(out.zone_event_frames);assert frames;f=frames[0];bits=[int(f.spikes_by_zone[1,0,int(c)]>0)for c in cells];assert bits==margins[-1]['actual_bits']
   loop=core.spiking_language_loop;mask=loop._final_zonal_source_mask(f);mesh=arr(f.mesh_activity*mask.to(f.mesh_activity.dtype));spikes=arr(f.spikes_by_zone)
   records.append(dict(**{k:v for k,v in active.items()if k!='text'},bits=bits,margin=margins[-1],native_final_count=int(torch.count_nonzero(f.mesh_final_source==1)),native_final_mass=float(f.mesh_activity[f.mesh_final_source==1].sum()),logit_sha=h(arr(logits)),mesh=mesh,spikes=spikes,event=bool(loop.last_spike_nonzero),tick=int(f.tick_id)))
  drive=None;return ret
 colcls.step=colstep;USNeuronPool.step=neuron;cls._language_token_distribution=dist
 try:
  for group,texts,labels in [('fit',sp['fit_sources'],sp['fit_labels']),('held',sp['held_sources'],sp['held_labels'])]:
   for text,label in zip(texts,labels):
    restore();zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};active=dict(group=group,text=text,source=sha256(text.encode()).hexdigest(),label=label)
    r=core.teacher_forced_likelihood(text,'white',native_trace_diagnostics=True);ticks+=r.get('measured_physical_ticks',0);active=None
    print(seed,arm,group,records[-1]['bits'],flush=True)
 finally:active=None;colcls.step=step0;USNeuronPool.step=neuron0;cls._language_token_distribution=dist0;restore()
 old=[]
 for text,target in OLD+OLD_HELD:
  restore();start=int(core.chemistry.tick)
  with core.evaluation_context():r=core.pure_neural_generate_response(text,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);ticks+=int(core.chemistry.tick)-start
  old.append(dict(source=sha256(text.encode()).hexdigest(),actual=r.get('selected_surface_token_ids',[]),eos=bool(r.get('stopped_by_learned_eos')),correct=r.get('selected_surface_token_ids',[])==core.encode_text(target) and bool(r.get('stopped_by_learned_eos')),finish=r.get('generation_finish_reason')))
 restore();assert data_sha256(core.spiking_language_loop.w_projector)==w0 and data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights))==op
 summary={}
 for group in ('fit','held'):
  a=[r for r in records if r['group']==group];X=np.array([r['bits']for r in a]);Y=np.array([r['label']for r in a]);summary[group]=dict(correct=(X==Y).sum(0).tolist(),n=len(a),distinct=len(set(tuple(x)for x in X)),complete=int((X==Y).all(1).sum()),final_sources=sum(r['native_final_count']for r in a))
 metrics={name:factor_ccgp(records,name,K)for name in ('mesh','spikes')}
 rr=[{**{k:v for k,v in x.items()if k not in ('mesh','spikes')},'mesh_sha':h(x['mesh']),'spikes_sha':h(x['spikes'])}for x in records]
 return dict(pin=pin,seed=seed,arm=arm,K=K,physical_ticks=ticks,plan_sha=sha256(planfile.read_bytes()).hexdigest(),frozen_w=w0,summary=summary,metrics=metrics,old=old,rows=rr)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('537a586ebdb5c15086690c983209b98ac1017f3908178c6932cf8293003a043f',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.plan,seed,a.arm);a.out.write_text(json.dumps(dict(scope='P320_multifactor_native_transport',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()

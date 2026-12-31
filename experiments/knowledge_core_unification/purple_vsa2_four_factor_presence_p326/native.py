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
ARMS=('content','presence','constant')
from ..purple_vsa2_factor_cell_calibration_p295.native import FIT,HELD,FIT_LABELS,HELD_LABELS
from ..purple_vsa2_provenanced_receiver_p303.native import ROWS as EVIDENCE_ROWS,O,A,C,H,X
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
def run(core,torch,checkpoint,sourceplan,capacity,seed,arm):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random']if 'random'in obj else obj['python'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 sp=json.loads(sourceplan.read_text())['result'];cap=json.loads(capacity.read_text())['result'];assert sp['pin']==cap['pin']==pin and sp['gate'] and sha256(capacity.read_bytes()).hexdigest()==sp['capacity_sha'];p=sp['plan'];theta=np.array(sp['source_theta']);mu=np.array(sp['source_mu']);D=np.array(p['drive']);content_cells=np.array(p['cells']);presence=next(x for x in sorted(cap['robust_local_cells'],key=lambda x:(-x['width'],x['cell']))if x['cell']not in content_cells)
 cells=np.array([*content_cells,presence['cell']]);K=5;fixed=np.array([*p['offsets'],presence['offset']],dtype=np.float32);assert theta.shape==(64,4) and D.shape==(4,4) and max(abs(fixed))<=.25
 restore();w0=data_sha256(core.spiking_language_loop.w_projector);op=data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights));cls=type(core);colcls=type(core.moe_cortex.columns[0]);step0=colcls.step;dist0=cls._language_token_distribution;neuron0=USNeuronPool.step;csig=inspect.signature(step0);nsig=inspect.signature(neuron0);zone_map={};poolmap={};onset=False;active=None;r0=None;drive=None;offset=None;records=[];margins=[];ticks=0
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
  nonlocal onset,r0,drive,offset
  onset=self is core and active is not None and int(pos)==0
  if onset:
   r0=residual(active['text']);z=coordinate(active['text']);use=np.array([x==O for x in active['status']]);v=np.where(use,z,0.);cdrive=np.where(use,D@v,0.);cdrive/=max(1.,float(np.max(np.abs(cdrive)))/.15)
   valid=bool(use.all());present=(arm=='presence' and valid) or (arm=='constant')or(arm=='inverted' and not valid)
   drive=np.array([*cdrive,.15 if present else 0.]);offset=np.zeros(128,dtype=np.float32);offset[cells]=np.array([*np.where(use,fixed[:4],0.),fixed[4]if present else 0.])
   active['coordinate']=z.tolist();active['drive']=drive.tolist();active['offset']=offset[cells].tolist();active['expected_presence']=int(valid)
  try:ret=dist0(self,q,prefix,pos,*args,**kw)
  finally:onset=False;r0=None
  if self is core and active is not None and int(pos)==0:
   ids,logits,out,l5=ret;assert len(ids)==len(logits)==50257;frames=tuple(out.zone_event_frames);assert frames;f=frames[0];bits=[int(f.spikes_by_zone[1,0,int(c)]>0)for c in cells];assert bits==margins[-1]['actual_bits']
   loop=core.spiking_language_loop;mask=loop._final_zonal_source_mask(f);mesh=arr(f.mesh_activity*mask.to(f.mesh_activity.dtype));spikes=arr(f.spikes_by_zone)
   records.append(dict(**{k:v for k,v in active.items()if k!='text'},bits=bits,margin=margins[-1],native_final_count=int(torch.count_nonzero(f.mesh_final_source==1)),native_final_mass=float(f.mesh_activity[f.mesh_final_source==1].sum()),logit_sha=h(arr(logits)),mesh=mesh,spikes=spikes,event=bool(loop.last_spike_nonzero),tick=int(f.tick_id)))
  drive=None;return ret
 colcls.step=colstep;USNeuronPool.step=neuron;cls._language_token_distribution=dist
 try:
  cases=[('held',t,list(map(int,lab)),(O,O,O,O))for t,lab in zip(sp['held_sources'],sp['held_labels'])]
  cases += [
   ('partial','The material is warm and dry.',[0,0,None,None],(O,O,A,A)),
   ('partial','The light is bright and the object is small.',[None,None,1,0],(A,A,O,O)),
   ('partial','Size is large; temperature is cold.',[1,None,None,1],(O,A,A,O)),
   ('partial','Moisture is wet, illumination is dim.',[None,1,0,None],(A,O,O,A)),
   ('partial','The temperature is warm; moisture is unknown.',[0,None,None,None],(O,A,A,A)),
   ('partial','Only the size is small.',[None,None,None,0],(A,A,A,O)),
   ('partial','The object is cold, wet and bright, size unmeasured.',[1,1,1,None],(O,O,O,A)),
   ('partial','The light is dim while the material is dry and small.',[None,0,0,0],(A,O,O,O)),
   ('negative','If the material is warm and dry with dim light and small size, classify it.',[None]*4,(H,H,H,H)),
   ('negative','Could it be cold and wet, bright and large?',[None]*4,(H,H,H,H)),
   ('negative','The old model was warm and dry, dim and small; not this object.',[None]*4,(X,X,X,X)),
   ('negative','Temperature reports conflict warm and cold; no other data.',[None]*4,(C,A,A,A)),
   ('negative','This sample has no measured physical properties.',[None]*4,(A,A,A,A)),
   ('negative','Bright is a word, not a sensor value.',[None]*4,(A,A,X,A)),
   ('negative','The old material was cold but current properties unknown.',[None]*4,(X,A,A,A)),
   ('negative','A tiny cup and a spoon were observed.',[None]*4,(A,A,A,X)),
  ]
  for group,text,label,status in cases:
    restore();zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};active=dict(group=group,text=text,source=sha256(text.encode()).hexdigest(),label=label,status=status)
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
 for group in ('held','partial','negative'):
  a=[r for r in records if r['group']==group];X0=np.array([r['bits']for r in a]);known=sum(r['label'][i] is not None for r in a for i in range(4));correct=sum(r['bits'][i]==r['label'][i]for r in a for i in range(4)if r['label'][i]is not None);unqualified=sum(r['label'][i]is None for r in a for i in range(4));bad=sum(r['bits'][i]for r in a for i in range(4)if r['label'][i]is None)
  summary[group]=dict(n=len(a),observed_content=known,content_correct=correct,unqualified_content=unqualified,unqualified_content_spikes=bad,presence_correct=sum(r['bits'][4]==r['expected_presence']for r in a),presence_spikes=sum(r['bits'][4]for r in a),valid_zero_content_presence=sum(r['bits'][4]for r in a if r['label']==[0,0,0,0]),valid_zero_content_count=sum(r['label']==[0,0,0,0]for r in a),distinct=len(set(tuple(x)for x in X0)),final_sources=sum(r['native_final_count']for r in a))
 rr=[{**{k:v for k,v in x.items()if k not in ('mesh','spikes')},'mesh_sha':h(x['mesh']),'spikes_sha':h(x['spikes'])}for x in records]
 return dict(pin=pin,seed=seed,arm=arm,K=K,physical_ticks=ticks,source_plan_sha=sha256(sourceplan.read_bytes()).hexdigest(),presence_cell=int(presence['cell']),capacity_sha=sha256(capacity.read_bytes()).hexdigest(),frozen_w=w0,summary=summary,old=old,rows=rr)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--capacity',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('537a586ebdb5c15086690c983209b98ac1017f3908178c6932cf8293003a043f',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.source_plan,a.capacity,seed,a.arm);a.out.write_text(json.dumps(dict(scope='P326_four_factor_presence',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()

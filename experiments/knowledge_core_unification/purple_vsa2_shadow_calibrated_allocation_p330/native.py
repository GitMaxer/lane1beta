import argparse,functools,inspect,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_global_margin_trial_p251.native import STATES2,TRAIN2,HELD2
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from ..purple_vsa2_native_wave_resume_p278.journal import WaveJournal
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.neuron import USNeuronPool
from ziwago.app.data import TokenizedDialogPair
ARMS=('adaptive','adaptive-zero','fixed')
import copy
def run(core,torch,checkpoint,sourceplan,calibration,arm,runtime):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);basepin=obj['pin'];core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==basepin;del obj
 loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
 train=[(t.format(a,b),label)for a,b,label in STATES2 for t in TRAIN2];held=[(HELD2[0].format(a,b),label)for a,b,label in STATES2]+[(HELD2[1].format(b,a),label)for a,b,label in STATES2]
 # Independently supplied known source-form membership, never response label.
 known={tuple(core.encode_text(p)):p for p,t in train+held};assert len(known)==16
 sp=json.loads(sourceplan.read_text())['result'];cp=json.loads(calibration.read_text())['result'];assert sp['pin']==cp['pin']==basepin and cp['gate'] and sha256(sourceplan.read_bytes()).hexdigest()==cp['source_plan_sha']
 p=cp['plan'];theta=np.array(sp['source_theta']);mu=np.array(sp['source_mu']);act=np.array(p['drive']);cells=np.array(p['cells']);offset=np.zeros(128,dtype=np.float32);offset[cells]=np.array(p['offsets'])
 def arr(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
 def h(x):return sha256(arr(x).astype('<f4').tobytes()).hexdigest()
 pstrip=" .,!?;:'()[]{}"+chr(34);ach_stop={"the","a","an","to","of","in","on","is","are","was","were","and","or","for","with","that","this","it","do","can","you","what","how","why","where","when","who","tell","me","about"}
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
 def dg():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
 cls=type(core);prep0=cls._prepare_language_query;comp0=cls._language_token_components;colcls=type(core.moe_cortex.columns[0]);col0=colcls.step;ns0=USNeuronPool.step;csig=inspect.signature(col0);nsig=inspect.signature(ns0);active=None;onset=False;r0=None;drive=None;zone_map={};poolmap={};records=[];cellrows=[];shadow_count=0;last_margin=None;phase='train';waveid=0
 @functools.wraps(prep0)
 def prep(self,prompt,*args,**kw):
  nonlocal active,zone_map,poolmap,last_margin
  if self is core:
   active=known.get(tuple(self.encode_text(prompt)));last_margin=None;zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)}
  return prep0(self,prompt,*args,**kw)
 @functools.wraps(col0)
 def col(self,*args,**kw):
  if not onset or zone_map.get(id(self))!=1:return col0(self,*args,**kw)
  b=csig.bind(self,*args,**kw);b.apply_defaults();x=b.arguments['x_ff'];scale=x.norm(dim=-1,keepdim=True);b.arguments['x_ff']=torch.nn.functional.normalize(x+r0.to(x)*scale,dim=-1)*scale;return col0(*b.args,**b.kwargs)
 @functools.wraps(ns0)
 def neuron(self,*args,**kw):
  nonlocal last_margin,shadow_count
  if not onset or poolmap.get(id(self))!=1:return ns0(self,*args,**kw)
  b=nsig.bind(self,*args,**kw);b.apply_defaults();ga=b.arguments['g_ampa'];refr=arr(self.refr)>0
  # Exact local neutral counterfactual on a disposable deep clone. This is
  # computation only, never advances organism clock nor emits actual Mesh.
  def signature(pool):
   return data_sha256({k:v.clone()for k,v in vars(pool).items()if isinstance(v,torch.Tensor)})
  owner0=signature(self);rng0=torch.random.get_rng_state();np0=np.random.get_state();rr0=random.getstate();clock=int(core.chemistry.tick)
  shadow=copy.deepcopy(self);shadow_b=nsig.bind(shadow,*args,**kw);shadow_b.apply_defaults()
  for k,v in list(shadow_b.arguments.items()):
   if isinstance(v,torch.Tensor):shadow_b.arguments[k]=v.detach().clone()
   elif isinstance(v,dict):shadow_b.arguments[k]=copy.deepcopy(v)
  shadow_b.arguments['experimental_local_vth_offset']=None
  try:neutral=ns0(*shadow_b.args,**shadow_b.kwargs)
  finally:torch.random.set_rng_state(rng0);np.random.set_state(np0);random.setstate(rr0)
  assert owner0==signature(self) and int(core.chemistry.tick)==clock and torch.equal(torch.random.get_rng_state(),rng0);shadow_count+=1
  base_margin=arr(neutral.v_s_pre_reset-neutral.theta_eff);down=arr(shadow.down_phase_mask)>0 if getattr(shadow,'enable_elif_metabolic_gate',False)else np.zeros(128,dtype=bool);eligible=~(refr|down)
  chosen=[];off=np.zeros(128,dtype=np.float32);gain=np.ones(128,dtype=np.float32);z=coordinate(active)
  for axis in (0,1):
   if arm=='fixed':c=int(cells[axis]);chosen.append(c);off[c]=offset[c];gain[c]=1.+float(drive[axis])
   else:
    pool=np.arange(axis,128,2);candidates=[int(c)for c in pool if eligible[c] and abs(base_margin[c])<=.25];c=min(candidates,key=lambda c:(abs(float(base_margin[c])),c))if candidates else None;chosen.append(c)
    if c is not None:off[c]=-float(base_margin[c]);gain[c]=1.+(.15*float(z[axis])if arm=='adaptive'else 0.)
  b.arguments['experimental_local_vth_offset']=torch.as_tensor(off,dtype=ga.dtype,device=ga.device).reshape(1,-1);b.arguments['g_ampa']=ga*torch.as_tensor(gain,dtype=ga.dtype,device=ga.device).reshape(1,-1)
  out=ns0(*b.args,**b.kwargs);m=arr(out.v_s_pre_reset-out.theta_eff);down2=arr(self.down_phase_mask)>0 if getattr(self,'enable_elif_metabolic_gate',False)else np.zeros(128,dtype=bool);spikes=arr(out.s)>0
  for axis,c in enumerate(chosen):
   cellrows.append(dict(wave=waveid,source=sha256(active.encode()).hexdigest(),axis=axis,chosen=c,coordinate=float(z[axis]),neutral_margin=None if c is None else float(base_margin[c]),shadow_eligible=None if c is None else bool(eligible[c]),actual_eligible=None if c is None else bool(not(refr[c]or down2[c])),actual_margin=None if c is None else float(m[c]),offset=None if c is None else float(off[c]),gain=None if c is None else float(gain[c]-1.),spike=None if c is None else bool(spikes[c]),actual_spike_count=int(spikes.sum()),shadow_spike_count=int(arr(neutral.s).sum())))
  return out
 @functools.wraps(comp0)
 def comp(self,q,prefix,pos,*args,**kw):
  nonlocal onset,r0,drive
  if self is not core or active is None or int(pos)!=0:return comp0(self,q,prefix,pos,*args,**kw)
  text=active;onset=True;r0=residual(text);z=coordinate(text);mix=z
  if arm=='swap':mix=z[::-1].copy()
  elif arm=='mixed':mix=np.array([[1.,-1.],[1.,1.]])@z/np.sqrt(2.)
  drive=act@mix;drive=drive/max(1.,float(np.max(np.abs(drive)))/.15)
  try:
   ret=comp0(self,q,prefix,pos,*args,**kw);out=ret[1];frames=tuple(out.zone_event_frames);assert len(frames)>=1;f=frames[0]
   records.append(dict(phase=phase,wave=waveid,source=sha256(text.encode()).hexdigest(),coordinate=z.tolist(),drive=drive.tolist(),actual_spikes=torch.nonzero(f.spikes_by_zone[1,0]>0).flatten().tolist(),zone1_final=int(torch.count_nonzero(f.mesh_final_source==1)),zone1_mass=float(f.mesh_activity[f.mesh_final_source==1].sum()),raster=h(f.spikes_by_zone),mesh=h(f.mesh_final_source),event=bool(loop.last_spike_nonzero),tick=int(f.tick_id),q=h(q),actual_frames=len(frames)))
   return ret
  finally:onset=False;r0=None;drive=None
 cls._prepare_language_query=prep;cls._language_token_components=comp;colcls.step=col;USNeuronPool.step=neuron
 waves=[]
 try:
  for i in range(1,3):
   waveid=i;pairs=[TokenizedDialogPair('p321-'+str(n),core.encode_text(q),core.encode_text(t),quality_reward_hint=2.)for n,(q,t)in enumerate(train)];start=int(core.chemistry.tick);before=len(records);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=16+i,training_modules='spiking,hippocampus');ticks=int(core.chemistry.tick)-start;assert len(records)-before==8
   waves.append(dict(wave=i,ticks=ticks,updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens')));print(arm,waves[-1],flush=True)
 finally:cls._prepare_language_query=prep0;cls._language_token_components=comp0;colcls.step=col0;USNeuronPool.step=ns0
 trrows=cellrows
 summary={}
 for wave in (1,2):
  a=[r for r in trrows if r['wave']==wave];assert len(a)==16;avail=[r for r in a if r['chosen']is not None and r['actual_eligible']];summary[str(wave)]=dict(n=len(a),available=len(avail),correct=sum(r['spike']==(r['coordinate']>0)for r in avail),spikes=sum(r['spike']for r in avail),both_available=sum(all(r['chosen']is not None and r['actual_eligible']for r in a[i:i+2])for i in range(0,len(a),2)))
 return dict(arm=arm,pin=basepin,physical_ticks=sum(w['ticks']for w in waves),shadow_computations=shadow_count,waves=waves,records=records,cellrows=cellrows,summary=summary)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--probe',action='store_true');a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('537a586ebdb5c15086690c983209b98ac1017f3908178c6932cf8293003a043f',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.source_plan,a.calibration,a.arm,runtime);a.out.write_text(json.dumps(dict(scope='P330_shadow_calibrated_allocation',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()

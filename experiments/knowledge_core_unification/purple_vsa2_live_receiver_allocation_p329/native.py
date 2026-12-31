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
ARMS=('learned','offset')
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
 cls=type(core);prep0=cls._prepare_language_query;comp0=cls._language_token_components;colcls=type(core.moe_cortex.columns[0]);col0=colcls.step;ns0=USNeuronPool.step;csig=inspect.signature(col0);nsig=inspect.signature(ns0);active=None;onset=False;r0=None;drive=None;zone_map={};poolmap={};records=[];cellrows=[];population=[];last_margin=None;phase='train';waveid=0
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
  nonlocal last_margin
  if active is None or poolmap.get(id(self))!=1:return ns0(self,*args,**kw)
  b=nsig.bind(self,*args,**kw);b.apply_defaults()
  ga=b.arguments['g_ampa'];gn=b.arguments['g_nmda'];gg=b.arguments['g_gaba'];pre=arr(self.v_s-self.theta);ampa=arr(ga);gaba=arr(gg);nmda=arr(gn);refr=arr(self.refr)>0;energy=arr(self.energy);prev=last_margin.copy()if last_margin is not None else np.zeros(128,dtype=np.float32)
  if onset:
   b.arguments['experimental_local_vth_offset']=torch.as_tensor(offset,dtype=ga.dtype,device=ga.device).reshape(1,-1)
   for name,k in [('g_ampa',0),('g_nmda',2)]:
    g=b.arguments[name];factor=torch.ones_like(g)
    for j,c in enumerate(cells):factor[:,c]=1.+float(drive[k+j])
    b.arguments[name]=g*factor
  out=ns0(*b.args,**b.kwargs);margin=arr(out.v_s_pre_reset-out.theta_eff);down=arr(self.down_phase_mask)>0 if getattr(self,'enable_elif_metabolic_gate',False)else np.zeros(128,dtype=bool);spikes=arr(out.s)>0
  if onset:
   neutral=margin.astype(float).copy();J=np.array(cp['jacobian']).mean(0);
   for j,c in enumerate(cells):neutral[c]-=float(offset[c])+J[j,j]*float(drive[j])
   eligible=~(refr|down)
   population.append(dict(wave=waveid,source=sha256(active.encode()).hexdigest(),features=np.stack([pre,ampa,gaba,prev,energy,nmda],axis=1).tolist(),neutral=neutral.tolist(),eligible=eligible.tolist(),spikes=spikes.tolist(),actual_margin=margin.tolist()))
  last_margin=margin.copy();return out
 @functools.wraps(comp0)
 def comp(self,q,prefix,pos,*args,**kw):
  nonlocal onset,r0,drive
  if self is not core or active is None or int(pos)!=0:return comp0(self,q,prefix,pos,*args,**kw)
  text=active;onset=True;r0=residual(text);z=coordinate(text);mix=z
  if arm=='swap':mix=z[::-1].copy()
  elif arm=='mixed':mix=np.array([[1.,-1.],[1.,1.]])@z/np.sqrt(2.)
  drive=act@mix if arm!='offset' else np.zeros(4);drive=drive/max(1.,float(np.max(np.abs(drive)))/.15)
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
 fit=[r for r in population if r['wave']==1];held=[r for r in population if r['wave']==2];assert len(fit)==len(held)==8
 A=np.array([r['features']for r in fit]);Y=np.array([r['neutral']for r in fit]);M=np.array([r['eligible']for r in fit]);B=np.array([r['features']for r in held]);H=np.array([r['neutral']for r in held]);E=np.array([r['eligible']for r in held]);x=A[M];y=Y[M];mu0=x.mean(0);sd=np.maximum(x.std(0),1e-6);Z=(x-mu0)/sd;coef=np.linalg.solve(Z.T@Z+.5*np.eye(Z.shape[1]),Z.T@(y-y.mean()));pred=(B-mu0)@coef+y.mean();static=np.median(Y,axis=0);static=np.broadcast_to(static,H.shape);threshold=.28
 scores={}
 for groups in (2,4):
  for name,P in [('predicted',pred),('pre_state',B[:,:,0]),('static',static)]:
   actual_groups=hits1=hits3=opp=0;counts=[]
   for i in range(len(held)):
    available_groups=0
    for g in range(groups):
     idx=np.arange(g,128,groups);idx=idx[E[i,idx]];available=idx[abs(H[i,idx])<=threshold]
     if len(available):
      actual_groups+=1;available_groups+=1
      order=idx[np.argsort(abs(P[i,idx]),kind='stable')];hits1+=int(int(order[0])in available);hits3+=int(np.isin(order[:3],available).any())
     opp+=len(available)
    counts.append(available_groups)
   scores[str(groups)+name]=dict(actual_available_groups=actual_groups,total_groups=len(held)*groups,top1=hits1,top3=hits3,opportunities=opp,per_source=counts)
 primary=scores['2predicted'];gate=sum(x>=2 for x in primary['per_source'])>=6 and primary['top3']>=.75*primary['actual_available_groups']
 return dict(arm=arm,pin=basepin,physical_ticks=sum(w['ticks']for w in waves),waves=waves,records=records,population=population,fit_coef=coef.tolist(),fit_mu=mu0.tolist(),fit_sd=sd.tolist(),fit_intercept=float(y.mean()),scores=scores,gate=bool(gate))
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--probe',action='store_true');a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('537a586ebdb5c15086690c983209b98ac1017f3908178c6932cf8293003a043f',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.source_plan,a.calibration,a.arm,runtime);a.out.write_text(json.dumps(dict(scope='P329_live_receiver_allocation',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()

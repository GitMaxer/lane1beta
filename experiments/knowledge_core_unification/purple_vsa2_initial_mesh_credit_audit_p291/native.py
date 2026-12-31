import argparse,functools,inspect,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD
from ..hmce.vsa2_projector.role_orientation import ASSETS
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
from ziwago.core.neuron import USNeuronPool
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(12031,12037)
def run(core,torch,seed,reference):
 import ziwago.cortex.spiking_language as mod
 loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
 cls=type(core);lcls=type(loop);comp0=cls._language_token_components;learn0=lcls.learn;up0=mod._update_projector;step0=USNeuronPool.step;csig=inspect.signature(comp0);poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};active=False;pos=None;pending=None;current=None;waveid=0;prep=[];receipts=[];waves=[];ticks=0
 @functools.wraps(step0)
 def step(self,g_ampa,g_nmda,g_gaba,*args,**kw):
  z=poolmap.get(id(self));observed=active and z is not None
  if observed:refr=self.refr.detach().clone()>0;tick=int(core.moe_cortex.global_clock_tick)
  out=step0(self,g_ampa,g_nmda,g_gaba,*args,**kw)
  if observed:
   down=self.down_phase_mask if getattr(self,'enable_elif_metabolic_gate',False) else torch.zeros_like(refr,dtype=torch.bool);prep.append(dict(wave=waveid,pos=pos,tick=tick,zone=z,refr=int(refr.sum()),down=int(down.sum()),spikes=int(out.s.sum())))
  return out
 @functools.wraps(comp0)
 def comp(self,*args,**kw):
  nonlocal pos,pending
  bound=csig.bind(self,*args,**kw);oldpos=pos
  if active and self is core:pos=int(bound.arguments['pos'])
  try:r=comp0(*bound.args,**bound.kwargs)
  finally:pos=oldpos
  if active and self is core:
   q=bound.arguments['q_vec'];prefix=bound.arguments['prefix'];output=r[1];ff=[]
   for f in output.zone_event_frames:
    ff.append(dict(tick=int(f.tick_id),raw=int(torch.count_nonzero(f.spikes_by_zone)),final_zonal=int(torch.count_nonzero(f.mesh_final_source>=0)),final_recurrent=int(torch.count_nonzero(f.mesh_final_source==-2)),zonal_mass=float(f.mesh_activity[f.mesh_final_source>=0].sum()),recurrent_mass=float(f.mesh_activity[f.mesh_final_source==-2].sum())))
   pending=dict(out=output,wave=waveid,pos=int(bound.arguments['pos']),query=sha256(q.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),prefix=list(map(int,prefix)),frames=ff)
  return r
 @functools.wraps(learn0)
 def learn(self,out,target,*args,**kw):
  nonlocal current,pending
  if self is not loop or not active:return learn0(self,out,target,*args,**kw)
  assert pending is not None and pending['out'] is out;current={k:v for k,v in pending.items() if k!='out'};current.update(target=int(target),updated=False)
  try:r=learn0(self,out,target,*args,**kw);return r
  finally:
   raw=sum(x['raw']for x in current['frames']);final=sum(x['final_zonal']for x in current['frames']);current['fate']='actual_update' if current['updated'] else 'no_raw_spike' if raw==0 else 'raw_no_final_zonal' if final==0 else 'final_no_update';receipts.append(current);current=None;pending=None
 def update(weights,features,error,gain,**kw):
  if active and current is not None:current['updated']=True
  return up0(weights,features,error,gain,**kw)
 cls._language_token_components=comp;lcls.learn=learn;mod._update_projector=update;USNeuronPool.step=step
 try:
  for i in (1,2):
   active=True;waveid=i;poolmap={id(c.pyr):k for k,c in enumerate(core.moe_cortex.columns)};pairs=[TokenizedDialogPair('p289-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(OLD)];start=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus');n=int(core.chemistry.tick)-start;active=False;ticks+=n;waves.append(dict(wave=i,ticks=n,updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens')));assert sum(x['updated']for x in receipts if x['wave']==i)==waves[-1]['updates'];print(seed,waves[-1],flush=True)
 finally:active=False;cls._language_token_components=comp0;lcls.learn=learn0;mod._update_projector=up0;USNeuronPool.step=step0
 baseline=json.loads(reference.read_text())['result'];assert baseline['waves'][:2]==waves;return dict(seed=seed,physical_ticks=ticks,waves=waves,parity=True,receipts=receipts,physiology=prep)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,seed,a.reference);a.out.write_text(json.dumps(dict(scope='P291_initial_mesh_credit',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()

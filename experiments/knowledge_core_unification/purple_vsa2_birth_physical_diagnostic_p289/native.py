import argparse,functools,json,random,inspect
from hashlib import sha256
from pathlib import Path
from collections import defaultdict
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.neuron import USNeuronPool
from ziwago.app.data import TokenizedDialogPair
SEEDS=(12031,12037)
def run(core,torch,seed):
 loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
 cls=type(core);comp0=cls._language_token_components;step0=USNeuronPool.step;poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};active=False;pos=None;waveid=0;rows=defaultdict(list);waves=[];evals=[];ticks=0
 @functools.wraps(comp0)
 def comp(self,*args,**kw):
  nonlocal pos
  before=pos;bound=inspect.signature(comp0).bind(self,*args,**kw)
  if self is core and active:pos=int(bound.arguments["pos"])
  try:return comp0(*bound.args,**bound.kwargs)
  finally:pos=before
 @functools.wraps(step0)
 def step(self,g_ampa,g_nmda,g_gaba,*args,**kw):
  z=poolmap.get(id(self));observed=active and z is not None
  if observed:refr=self.refr.detach().clone()>0;energy=float(self.energy.mean());a=float(g_ampa.mean());n=float(g_nmda.mean());g=float(g_gaba.mean())
  out=step0(self,g_ampa,g_nmda,g_gaba,*args,**kw)
  if observed:
   down=self.down_phase_mask if getattr(self,'enable_elif_metabolic_gate',False) else torch.zeros_like(refr,dtype=torch.bool);eligible=~(refr|down);m=out.v_s_pre_reset-out.theta_eff;eligible_m=m[eligible];stage='prep' if pos is None else 'onset' if pos==0 else 'continuation';rows[(waveid,stage,z)].append(dict(cells=int(m.numel()),refractory=int(refr.sum()),down=int(down.sum()),both=int((refr&down).sum()),eligible=int(eligible.sum()),eligible_positive=int((eligible_m>0).sum()),spikes=int(out.s.sum()),ampa=a,nmda=n,gaba=g,energy=energy,margin_mean=float(m.mean()),eligible_margin_max=float(eligible_m.max()) if eligible_m.numel() else None))
  return out
 # Preserve original positional parameter name and binding via wraps.
 cls._language_token_components=comp;USNeuronPool.step=step;initial=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
 try:
  for i in range(1,5):
   waveid=i;active=True;poolmap={id(c.pyr):k for k,c in enumerate(core.moe_cortex.columns)};pairs=[TokenizedDialogPair('p289-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(OLD)];start=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus');n=int(core.chemistry.tick)-start;active=False;ticks+=n;waves.append(dict(wave=i,ticks=n,updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens')));assert len(loop.token_ids)==50257;print(seed,waves[-1],flush=True)
   if i in (2,4):
    g=dict(old=test_rows(core,OLD,torch),held=test_rows(core,OLD_HELD,torch));ticks+=sum(r['teacher']['physical_ticks']+r['free_physical_ticks'] for x in g.values()for r in x);evals.append(dict(wave=i,groups=g,scores={k:sum(r['free_correct']for r in v)for k,v in g.items()}))
 finally:active=False;cls._language_token_components=comp0;USNeuronPool.step=step0
 result=[]
 for (w,stage,z),vv in sorted(rows.items()):
  sums={k:sum(x[k] for x in vv)for k in ('cells','refractory','down','both','eligible','eligible_positive','spikes')};assert sums['cells']==sums['eligible']+sums['refractory']+sums['down']-sums['both'];means={k:float(np.mean([x[k] for x in vv]))for k in ('ampa','nmda','gaba','energy','margin_mean')};em=[x['eligible_margin_max']for x in vv if x['eligible_margin_max'] is not None];result.append(dict(wave=w,stage=stage,zone=z,frames=len(vv),count=sums,means=means,max_eligible_margin=max(em)if em else None))
 return dict(seed=seed,initial=initial,physical_ticks=ticks,waves=waves,observations=result,evaluations=evals)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,seed);a.out.write_text(json.dumps(dict(scope='P289_birth_physical_diagnostic',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()

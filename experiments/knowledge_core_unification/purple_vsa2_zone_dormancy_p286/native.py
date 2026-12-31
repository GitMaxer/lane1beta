import argparse,functools,inspect,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_global_margin_trial_p251.native import STATES2,TRAIN2
from ..hmce.vsa2_projector.role_orientation import ASSETS
from ..purple_vsa2_native_first_loss_p258.native import vec,h
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.neuron import USNeuronPool
SEEDS=(11867,12031,12037)
def arr(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
def run(core,torch,seed,checkpoint,reference):
 if checkpoint:
  obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'];del obj
 else:
  start=int(core.chemistry.tick);core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw));assert len(core.spiking_language_loop.token_ids)==50257 and int(core.chemistry.tick)==start
  base=core.export_runtime_state();pin=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate()
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 ref={} if reference is None else {(r['source'],r['pos']):r['logit_sha'] for r in json.loads(reference.read_text())['seeds']['11867']['rows']};restore();prompts=[(t.format(a,b),label) for a,b,label in STATES2 for t in TRAIN2];poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};cls=type(core);dist0=cls._language_token_distribution;step0=USNeuronPool.step;sig=inspect.signature(step0);active=None;measured={};rows=[];ticks=0
 @functools.wraps(step0)
 def step(self,g_ampa,g_nmda,g_gaba,*args,**kw):
  zone=poolmap.get(id(self));observed=active is not None and zone is not None
  if observed:
   tick=int(core.moe_cortex.global_clock_tick);pre=arr(self.refr);energy=arr(self.energy);ain=arr(g_ampa);nin=arr(g_nmda);gin=arr(g_gaba);bound=sig.bind(self,g_ampa,g_nmda,g_gaba,*args,**kw);bound.apply_defaults();chem={k:float(bound.arguments[k]) for k in ('ach','ne','histamine','vth_shift','p_rel','gaba_tonic')}
  out=step0(self,g_ampa,g_nmda,g_gaba,*args,**kw)
  if observed:
   key=(tick,zone);assert key not in measured;down=arr(self.down_phase_mask) if getattr(self,'enable_elif_metabolic_gate',False) else np.zeros_like(pre);v=arr(out.v_s_pre_reset);theta=arr(out.theta_eff);measured[key]=dict(ampa=ain,nmda=nin,gaba=gin,vd=arr(out.v_d),va=arr(out.v_a),vs=v,theta=theta,margin=v-theta,refr=pre,energy=energy,down=down,spikes=arr(out.s),chem=chem)
  return out
 @functools.wraps(dist0)
 def dist(self,q,prefix,pos,*args,**kw):
  ret=dist0(self,q,prefix,pos,*args,**kw)
  if self is not core or active is None:return ret
  ids,logits,out,l5=ret;assert len(ids)==len(logits)==50257;p,label=active;source=sha256(p.encode()).hexdigest();log=h(vec(logits));parity=ref.get((source,int(pos)))==log if ref else None
  if ref:assert parity
  frames=[]
  for f in out.zone_event_frames:
   tick=int(f.tick_id);zs=[]
   for z in f.active_zone_ids:
    q=measured[(tick,int(z))];assert np.array_equal(q['spikes'],arr(f.spikes_by_zone[int(z)]));eligible=(q['refr']<=0)&(q['down']==0);v=q['margin'][eligible];data={k:dict(mean=float(np.mean(q[k])),min=float(np.min(q[k])),max=float(np.max(q[k]))) for k in ('ampa','nmda','gaba','vd','va','vs','theta','margin','energy')};zs.append(dict(zone=int(z),eligible=int(eligible.sum()),blocked=int((~eligible).sum()),positive=int((v>0).sum()),spikes=int(q['spikes'].sum()),final_count=int(torch.count_nonzero(f.mesh_final_source==z)),mass=float(f.mesh_activity[f.mesh_final_source==z].sum()),weight=float(f.zone_weights[z]),chem=q['chem'],stats=data,eligible_margin_quantiles=[float(y) for y in np.quantile(v,[0,.1,.5,.9,1])] if len(v) else None))
   frames.append(dict(tick=tick,zones=zs))
  rows.append(dict(source=source,label=label,pos=int(pos),parity=parity,logit=log,frames=frames));return ret
 USNeuronPool.step=step;cls._language_token_distribution=dist
 try:
  for p,t in prompts:
   restore();poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};measured.clear();active=(p,t);r=core.teacher_forced_likelihood(p,t,native_trace_diagnostics=True);assert r.get('measured_physical_ticks',0)>0;ticks+=r['measured_physical_ticks'];active=None;print(seed,t,flush=True)
 finally:active=None;USNeuronPool.step=step0;cls._language_token_distribution=dist0;restore()
 return dict(seed=seed,pin=pin,physical_ticks=ticks,positions=len(rows),baseline_parity=sum(r['parity'] is True for r in rows),rows=rows)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path);p.add_argument('--reference',type=Path);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve();assert (a.seed==11867)==bool(a.checkpoint) and bool(a.checkpoint)==bool(a.reference)
 for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,seed,a.checkpoint,a.reference);a.out.write_text(json.dumps(dict(scope='P286_zone_dormancy',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()

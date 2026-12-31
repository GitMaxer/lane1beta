import argparse,functools,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_global_margin_trial_p251.native import STATES2,TRAIN2,HELD2
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.neuron import USNeuronPool

def arr(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
def hashv(x):return sha256(x.astype('<f4').tobytes()).hexdigest()
def run(core,torch,checkpoint,reference):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 ref=json.loads(reference.read_text())['seeds']['11867'];assert ref['pin']==pin;old={(r['source'],r['pos']):r for r in ref['rows']};restore()
 train=[(t.format(a,b),label) for a,b,label in STATES2 for t in TRAIN2];held=[(HELD2[0].format(a,b),label) for a,b,label in STATES2]+[(HELD2[1].format(b,a),label) for a,b,label in STATES2]
 rows=[];active=None;measured={};ticks=0;poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};cls=type(core);dist0=cls._language_token_distribution;step0=USNeuronPool.step
 @functools.wraps(step0)
 def step(self,g_ampa,g_nmda,g_gaba,*args,**kw):
  zone=poolmap.get(id(self));observed=active is not None and zone is not None
  if observed:
   tick=int(core.moe_cortex.global_clock_tick);pre=arr(self.refr);energy=arr(self.energy);ain=arr(g_ampa);nin=arr(g_nmda);gin=arr(g_gaba)
  out=step0(self,g_ampa,g_nmda,g_gaba,*args,**kw)
  if observed:
   key=(tick,zone);assert key not in measured;down=arr(self.down_phase_mask) if getattr(self,'enable_elif_metabolic_gate',False) else np.zeros_like(pre)
   vv=arr(out.v_s_pre_reset);theta=arr(out.theta_eff);measured[key]=dict(ampa=ain,nmda=nin,gaba=gin,vd=arr(out.v_d),va=arr(out.v_a),vs=vv,theta=theta,margin=vv-theta,refr=pre,energy=energy,down=down,spikes=arr(out.s))
  return out
 @functools.wraps(dist0)
 def dist(self,q,prefix,pos,*args,**kw):
  ret=dist0(self,q,prefix,pos,*args,**kw)
  if self is not core or active is None:return ret
  ids,logits,out,l5=ret;assert len(ids)==len(logits)==50257;group,p,label=active;source=sha256(p.encode()).hexdigest();r=old[(source,int(pos))];assert hashv(arr(logits))==r['logit_sha'];frames=[]
  for frame in out.zone_event_frames:
   tick=int(frame.tick_id);zones=[]
   for z in frame.active_zone_ids:
    key=(tick,int(z));assert key in measured;zv=measured[key];assert np.array_equal(zv['spikes'],arr(frame.spikes_by_zone[int(z)]));zones.append((int(z),zv|dict(afferents=arr(frame.zone_afferents[int(z)]))))
   frames.append(dict(tick=tick,zones=zones,router=arr(frame.router_input),weights=arr(frame.zone_weights),raster=arr(frame.spikes_by_zone),source=arr(frame.mesh_final_source),mesh=arr(frame.mesh_activity)))
  rows.append(dict(group=group,label=label,source=source,pos=int(pos),frames=frames,logit=r['logit_sha']));return ret
 USNeuronPool.step=step;cls._language_token_distribution=dist
 try:
  for group,p,label in [('new',p,t) for p,t in train]+[('newheld',p,t) for p,t in held]:
   restore();poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};measured.clear();active=(group,p,label);before=len(rows);r=core.teacher_forced_likelihood(p,label,native_trace_diagnostics=True);ticks+=r.get('measured_physical_ticks',0);assert len(rows)>before;active=None;print(group,label,len(rows)-before,flush=True)
 finally:active=None;USNeuronPool.step=step0;cls._language_token_distribution=dist0;restore()
 pairs=[]
 for group in ('new','newheld'):
  onset=[r for r in rows if r['group']==group and r['pos']==0]
  for a,b in [('red','blue'),('green','yellow')]:
   x=[r for r in onset if r['label']==a];y=[r for r in onset if r['label']==b];assert len(x)==len(y)==2
   for l,r in zip(x,y):
    zz=[];assert len(l['frames'])==len(r['frames'])
    for lf,rf in zip(l['frames'],r['frames']):
     assert lf['tick']==rf['tick'] and [z for z,_ in lf['zones']]==[z for z,_ in rf['zones']];zrows=[]
     for (z,v),(_,w) in zip(lf['zones'],rf['zones']):
      diff={k:float(np.max(np.abs(v[k]-w[k]))) for k in v};eligible=(v['refr']<=0)&(w['refr']<=0)&(v['down']==0)&(w['down']==0);em=v['margin'][eligible];fm=w['margin'][eligible];sign=int(np.sum((em>0)!=(fm>0)));near={str(t):int(np.sum((np.abs(em)<t)|(np.abs(fm)<t))) for t in (.1,.5,1.)};zrows.append(dict(zone=z,max_diff=diff,sign_changes_eligible=sign,eligible=int(eligible.sum()),near=near,blocked=int((~eligible).sum()),margin_min_abs=float(min(np.min(np.abs(em)),np.min(np.abs(fm)))) if len(em) else None))
     zz.append(dict(tick=lf['tick'],max_diff={k:float(np.max(np.abs(lf[k]-rf[k]))) for k in ('router','weights','raster','source','mesh')},zones=zrows))
    pairs.append(dict(group=group,a=l['source'],b=r['source'],frames=zz))
 return dict(pin=pin,physical_ticks=ticks,positions=len(rows),logit_parity=len(rows),pairs=pairs)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233)
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.reference);a.out.write_text(json.dumps(dict(scope='P270_physical_first_loss',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()

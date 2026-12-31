import argparse,functools,inspect,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.neuron import USNeuronPool
FIT=('The recorded object is hot and wet.','The recorded object is cold and dry.','A small lamp emits a dim light.','A large lamp emits a bright light.','The vessel contains gas and oil.','The gate is on and the light is red.','Ada greets Eve near the station.','Bo greets Li near the station.')
HELD=('Sample reading: warm temperature and wet moisture.','Sample reading: cold temperature and dry moisture.','The marked panel has a red sign.','The marked panel has a tan sign.','The reported state is low.','The reported state is high.','Eve follows Ada in the hallway.','Li follows Bo in the hallway.')
def arr(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
def run(core,torch,checkpoint):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 restore();cls=type(core);colcls=type(core.moe_cortex.columns[0]);step0=colcls.step;dist0=cls._language_token_distribution;neuron0=USNeuronPool.step;csig=inspect.signature(step0);active=None;onset=False;r0=None;zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};records=[];current=[];ticks=0
 pstrip=" .,!?;:'()[]{}"+chr(34);ach_stop={"the","a","an","to","of","in","on","is","are","was","were","and","or","for","with","that","this","it","do","can","you","what","how","why","where","when","who","tell","me","about"}
 def residual(text):
  ids=core.clause_content_ids(core.encode_text(text)) or core.encode_text(text)
  def analog(n):
   vs=[]
   for j,i in enumerate(ids):
    w=core.decode_token(i).strip(pstrip).lower();gain=3.5*(1+.15*j/max(1,len(ids))) if len(w)>=n and w not in ach_stop else .25;vs.append(core.get_vec64(i)*gain)
   return torch.nn.functional.normalize(torch.stack(vs).sum(0),dim=0)
  return analog(3)-analog(4)
 @functools.wraps(step0)
 def colstep(self,*args,**kw):
  if active is None or not onset or zone_map.get(id(self))!=1:return step0(self,*args,**kw)
  b=csig.bind(self,*args,**kw);b.apply_defaults();assert b.arguments['learn'] is False;x=b.arguments['x_ff'];scale=x.norm(dim=-1,keepdim=True);b.arguments['x_ff']=torch.nn.functional.normalize(x+r0.to(x)*scale,dim=-1)*scale;return step0(*b.args,**b.kwargs)
 @functools.wraps(neuron0)
 def neuron(self,*args,**kw):
  observed=active is not None and onset and poolmap.get(id(self))==1
  if observed:refr=self.refr.detach().clone()>0;tick=int(core.moe_cortex.global_clock_tick)
  out=neuron0(self,*args,**kw)
  if observed:
   down=self.down_phase_mask if getattr(self,'enable_elif_metabolic_gate',False) else torch.zeros_like(refr,dtype=torch.bool);mask=~(refr|down);m=arr(out.v_s_pre_reset-out.theta_eff);eligible=arr(mask)>0;sp=arr(out.s)>0;assert np.array_equal((m>0)&eligible,sp);current.append(dict(tick=tick,margin=m,eligible=eligible,spikes=sp))
  return out
 @functools.wraps(dist0)
 def dist(self,q,prefix,pos,*args,**kw):
  nonlocal onset,r0
  onset=(self is core and active is not None and int(pos)==0)
  if onset:r0=residual(active)
  try:return dist0(self,q,prefix,pos,*args,**kw)
  finally:onset=False;r0=None
 colcls.step=colstep;USNeuronPool.step=neuron;cls._language_token_distribution=dist
 try:
  for p in FIT+HELD:
   restore();zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};current.clear();active=p;r=core.teacher_forced_likelihood(p,'white',native_trace_diagnostics=True);ticks+=r.get('measured_physical_ticks',0);active=None;assert len(current)>=1;records.append(dict(source=sha256(p.encode()).hexdigest(),onset_frames=len(current),**current[0]));print(p,flush=True)
 finally:active=None;colcls.step=step0;USNeuronPool.step=neuron0;cls._language_token_distribution=dist0;restore()
 fit=records[:len(FIT)];held=records[len(FIT):];A=np.stack([r['margin']for r in fit]);M=np.stack([r['eligible']for r in fit]);offset=np.zeros(A.shape[1],dtype=np.float64)
 for i in range(A.shape[1]):
  q=A[M[:,i],i]
  if len(q)>=4:
   med=float(np.median(q));spread=float(np.max(q)-np.min(q))
   if -.25<=med<0 and spread>=.002:offset[i]=min(.25,-med+.0001)
 inds=np.flatnonzero(offset);goal=int(np.sum(((A+offset)>0)&M));q=A[M];possible=np.sort(-q[q<=0]);uniform=0. if goal<=int(np.sum((A>0)&M)) or not len(possible) else min(.25,float(possible[min(len(possible)-1,goal-int(np.sum((A>0)&M))-1)])+.0001);sham=offset.copy();sham[inds]=np.roll(sham[inds],1);assert len(inds)<2 or not np.array_equal(sham,offset)
 def evaluate(rows,off):
  patterns=np.stack([(r['margin']+off>0)&r['eligible'] for r in rows]);dif=[int(np.count_nonzero(a!=b))for i,a in enumerate(patterns)for b in patterns[:i]];return dict(distinct=len(set(x.tobytes()for x in patterns)),mean_crossings=float(np.mean(patterns.sum(1))),active_cells=int(patterns.any(0).sum()),mean_pair_hamming=float(np.mean(dif)),counts=patterns.sum(1).tolist())
 candidates={'observed':np.zeros_like(offset),'heterogeneous':offset,'uniform_fit_budget':np.full_like(offset,uniform),'permuted':sham,'scalar_P287':np.full_like(offset,.1828197479248044)};metrics={k:dict(fit=evaluate(fit,v),held=evaluate(held,v))for k,v in candidates.items()};h=metrics['heterogeneous']['held'];gate=len(inds)>=2 and h['distinct']>=3 and h['distinct']>=max(metrics['uniform_fit_budget']['held']['distinct'],metrics['permuted']['held']['distinct'])+2 and h['mean_crossings']<=8
 return dict(pin=pin,physical_ticks=ticks,selected_cells=inds.tolist(),offsets=offset.tolist(),uniform=uniform,checks=metrics,gate=bool(gate),source_receipts=[dict(source=r['source'],tick=r['tick'],onset_frames=r['onset_frames'],margin_sha=sha256(r['margin'].astype('<f4').tobytes()).hexdigest(),eligible=int(r['eligible'].sum()),spikes=int(r['spikes'].sum()))for r in records])
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  r=run(core,torch,a.checkpoint);old=json.loads(a.reference.read_text())['result'];assert r['pin']==old['pin'] and r['source_receipts']==old['source_receipts'] and r['offsets']==old['offsets'];r['exact_replay']=True;a.out.write_text(json.dumps(dict(scope='P292_cell_margin_nonidentity_swap',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()

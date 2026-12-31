import argparse,functools,inspect,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.neuron import USNeuronPool
from ..purple_vsa2_global_margin_trial_p251.native import STATES2,TRAIN2,HELD2
# Calibration supervision is actual observed source property, not the assigned answer.
FIT=tuple(t.format(a,b) for a,b,_ in STATES2 for t in TRAIN2)
HELD=tuple([HELD2[0].format(a,b) for a,b,_ in STATES2]+[HELD2[1].format(b,a) for a,b,_ in STATES2])
FIT_LABELS=np.array([[i//2,i%2] for i in range(4) for _ in TRAIN2],dtype=int)
HELD_LABELS=np.array([[i//2,i%2] for _ in range(2) for i in range(4)],dtype=int)
CAL=("The recorded object is hot and wet.","A small lamp emits a dim light.","The gate is on and the light is red.","Ada greets Eve near the station.","Bo greets Li near the station.","A vessel holds clean water.")
EPS=.15
LEVELS=(0.,.25,.50)
DIM=1
CELLS=tuple(range(128))
def arr(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
def run(core,torch,checkpoint):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'] if 'random'in obj else obj['python'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 restore();cls=type(core);colcls=type(core.moe_cortex.columns[0]);step0=colcls.step;dist0=cls._language_token_distribution;neuron0=USNeuronPool.step;csig=inspect.signature(step0);active=None;onset=False;r0=None;drive=None;zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};records=[];current=[];ticks=0
 pstrip=" .,!?;:'()[]{}"+chr(34);ach_stop={"the","a","an","to","of","in","on","is","are","was","were","and","or","for","with","that","this","it","do","can","you","what","how","why","where","when","who","tell","me","about"}
 def source_vec(text):
  ids=core.encode_text(text);return arr(torch.nn.functional.normalize(torch.stack([core.get_vec64(i) for i in ids]).sum(0),dim=0))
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
  if observed and drive is not None:
   bb=inspect.signature(neuron0).bind(self,*args,**kw);bb.apply_defaults()
   gains=[]
   for name,k in [('g_ampa',0)]:
    g=bb.arguments[name];v=torch.full_like(g,1.+float(drive[0]))
    gains.append((name,arr(g),arr(g*v)));bb.arguments[name]=g*v
   out=neuron0(*bb.args,**bb.kwargs)
  else:
   out=neuron0(self,*args,**kw);gains=[]
  if observed:
   down=self.down_phase_mask if getattr(self,'enable_elif_metabolic_gate',False) else torch.zeros_like(refr,dtype=torch.bool);mask=~(refr|down);m=arr(out.v_s_pre_reset-out.theta_eff);eligible=arr(mask)>0;sp=arr(out.s)>0;assert np.array_equal((m>0)&eligible,sp);current.append(dict(tick=tick,margin=m,eligible=eligible,spikes=sp,gains=gains))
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
  tasks=[(p,np.array([level+sg*EPS],dtype=np.float32),li,sg)for p in CAL for li,level in enumerate(LEVELS)for sg in (0,-1,1)]
  for p,drive,di,sg in tasks:
   restore();zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};current.clear();active=p;r=core.teacher_forced_likelihood(p,'white',native_trace_diagnostics=True);ticks+=r.get('measured_physical_ticks',0);active=None;assert len(current)>=1;records.append(dict(source=sha256(p.encode()).hexdigest(),onset_frames=len(current),source_vec=source_vec(p),direction=di,sign=sg,**current[0]));print(p,di,sg,flush=True)
 finally:active=None;colcls.step=step0;USNeuronPool.step=neuron0;cls._language_token_distribution=dist0;restore()
 levels=[];best={}
 for li,lev in enumerate(LEVELS):
  contexts=[]
  for i,p in enumerate(CAL):
   start=i*len(LEVELS)*3+li*3;part=records[start:start+3];base=part[0]
   assert base['direction']==li and base['sign']==0
   elig=np.logical_and.reduce([r['eligible']for r in part])
   J=(part[2]['margin']-part[1]['margin'])/(2*EPS);err=abs((part[2]['margin']+part[1]['margin'])/2-base['margin'])
   contexts.append((base['margin'],elig,J,err))
  B=np.stack([c[0]for c in contexts]);J=np.stack([c[2]for c in contexts]);E=np.stack([c[3]for c in contexts]);elig=np.logical_and.reduce([c[1]for c in contexts]);usable=[]
  for i in np.flatnonzero(elig):
   if np.min(J[:,i])<=0:continue
   lo=max(-.25,float(np.max(-B[:,i]-.15*J[:,i]+E[:,i]+1e-5)));hi=min(.25,float(np.min(-B[:,i]+.15*J[:,i]-E[:,i]-1e-5)))
   if lo<hi:
    rec=dict(cell=int(i),baseline_gain=lev,offset=(lo+hi)/2,lower=lo,upper=hi,width=hi-lo,worst_derivative=float(J[:,i].min()),worst_nonlin=float(E[:,i].max()))
    usable.append(rec);best.setdefault(int(i),rec)
  ends=sorted(set([-.25,.25]+[u[k]for u in usable for k in ('lower','upper')]));shifts=ends+[(x+y)/2 for x,y in zip(ends,ends[1:])];global_best=max((sum(u['lower']<sh<u['upper']for u in usable),sh)for sh in shifts)
  levels.append(dict(baseline_gain=lev,eligible_all=int(elig.sum()),usable=usable,uniform_best=list(global_best),actual_margin=B.tolist(),derivative=J.tolist(),nonlinearity=E.tolist(),baseline_spike_counts=[int(records[i*len(LEVELS)*3+li*3]['spikes'].sum())for i in range(len(CAL))]))
 # Minimal per-cell baseline gain, then widest robust margin; fixed ≤8-cell budget.
 chosen=sorted(best.values(),key=lambda x:(x['baseline_gain'],-x['width'],x['cell']))[:8]
 return dict(pin=pin,physical_ticks=ticks,levels=levels,minimal_local_plan=chosen,unique_recruitable=len(best),gate=len(chosen)>=3,margin_receipts=[dict(source=r['source'],level=r['direction'],sign=r['sign'],margin_sha=sha256(r['margin'].astype('<f4').tobytes()).hexdigest(),eligible=int(r['eligible'].sum()),spikes=int(r['spikes'].sum()))for r in records])
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint);a.out.write_text(json.dumps(dict(scope='P314_bounded_receiver_recruitment',seed=seed,runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()

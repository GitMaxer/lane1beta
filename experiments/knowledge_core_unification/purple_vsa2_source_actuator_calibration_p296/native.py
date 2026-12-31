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
CAL=("A large lamp emits a bright light.","The vessel contains gas and oil.")
EPS=.10
DIM=8
def arr(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
def run(core,torch,checkpoint):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'];del obj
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
  b=csig.bind(self,*args,**kw);b.apply_defaults();assert b.arguments['learn'] is False;x=b.arguments['x_ff'];scale=x.norm(dim=-1,keepdim=True);b.arguments['x_ff']=torch.nn.functional.normalize(x+(r0.to(x)+torch.as_tensor(drive,dtype=x.dtype,device=x.device))*scale,dim=-1)*scale;return step0(*b.args,**b.kwargs)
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
  rng=np.random.default_rng(296);BASIS=np.linalg.qr(rng.normal(size=(64,DIM)))[0].T.astype(np.float32);tasks=[(p,np.zeros(64,dtype=np.float32),-1,0) for p in FIT+HELD]+[(p,v,i,sg) for p in CAL for i,sg,v in [(-1,0,np.zeros(64,dtype=np.float32))]+[(i,sg,sg*EPS*BASIS[i])for i in range(DIM)for sg in (-1,1)]]
  for p,drive,di,sg in tasks:
   restore();zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};current.clear();active=p;r=core.teacher_forced_likelihood(p,'white',native_trace_diagnostics=True);ticks+=r.get('measured_physical_ticks',0);active=None;assert len(current)>=1;records.append(dict(source=sha256(p.encode()).hexdigest(),onset_frames=len(current),source_vec=source_vec(p),direction=di,sign=sg,**current[0]));print(p,di,sg,flush=True)
 finally:active=None;colcls.step=step0;USNeuronPool.step=neuron0;cls._language_token_distribution=dist0;restore()
 # Fit source access coordinates solely on known observed source properties, never target.
 X=np.stack([r["source_vec"] for r in records[:16]]).astype(float);mu=X[:8].mean(0);Z=X-mu;Y=2*FIT_LABELS-1
 coef=np.linalg.solve(Z[:8].T@Z[:8]+.01*np.eye(64),Z[:8].T@Y);pred=Z@coef
 srcfit=((pred[:8]>0)==FIT_LABELS).sum(0).tolist();srcheld=((pred[8:]>0)==HELD_LABELS).sum(0).tolist()
 # Central differential response in two independent, unlabeled physiology contexts.
 contexts=[]
 for i,p in enumerate(CAL):
  part=records[16+i*(2*DIM+1):16+(i+1)*(2*DIM+1)];base=part[0]
  assert base["direction"]==-1
  elig=np.logical_and.reduce([r["eligible"]for r in part])
  J=np.stack([(part[2*j+2]["margin"]-part[2*j+1]["margin"])/(2*EPS) for j in range(DIM)],axis=1)
  err=np.stack([abs((part[2*j+2]["margin"]+part[2*j+1]["margin"])/2-base["margin"]) for j in range(DIM)],axis=1)
  contexts.append((base["margin"],elig,J,err))
 common=np.logical_and.reduce([c[1]&(abs(c[0])<=.25)for c in contexts])
 cells=np.flatnonzero(common);best=None
 for i in cells:
  for j in cells:
   if i>=j:continue
   J=np.stack([c[2][[i,j]]for c in contexts])
   A=J.mean(0);sv=np.linalg.svd(A,compute_uv=False)
   if sv[-1]<1e-4:continue
   inv=np.linalg.pinv(A,rcond=1e-5);norm=np.linalg.norm(inv,axis=0).max();drive2=inv*min(.10,.10/max(norm,1e-8));responses=J@drive2
   diag=np.array([responses[:,a,a] for a in range(2)]);cross=np.array([abs(responses[:,1-a,a]) for a in range(2)])
   robust=float(diag.min());ratio=float((cross/np.maximum(diag,1e-8)).max());err=max(float(c[3][[i,j]].max())for c in contexts)
   key=(robust/(1+ratio+err),-ratio,-err,-i,-j)
   if robust>0 and (best is None or key>best[0]):best=(key,[int(i),int(j)],drive2,responses,robust,ratio,err)
 plan=None;gate=False
 if best:
  _,selected,drive2,responses,robust,ratio,err=best
  offsets=[-float(np.mean([c[0][j]for c in contexts]))for j in selected]
  # Offset must preserve eligibility and never exceed the preregistered .25 mV bound.
  plan=dict(cells=selected,drive=(BASIS.T@drive2).tolist(),responses=responses.tolist(),robust=robust,cross_ratio=ratio,finite_difference_nonlin=err,offsets=offsets)
  gate=min(srcheld)>=6 and robust>=.002 and ratio<=.5 and max(abs(x)for x in offsets)<=.25
 return dict(pin=pin,physical_ticks=ticks,source_fit=srcfit,source_held=srcheld,source_predictions=pred.tolist(),source_theta=coef.tolist(),source_mu=mu.tolist(),common_cells=cells.tolist(),plan=plan,gate=bool(gate),calibration_receipts=[dict(source=r["source"],direction=r["direction"],sign=r["sign"],margin_sha=sha256(r["margin"].astype("<f4").tobytes()).hexdigest(),eligible=int(r["eligible"].sum()),spikes=int(r["spikes"].sum()))for r in records])
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint);a.out.write_text(json.dumps(dict(scope='P296_source_actuator_calibration',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()

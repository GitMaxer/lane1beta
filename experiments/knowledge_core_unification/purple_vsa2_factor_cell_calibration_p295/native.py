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
 fit=records[:len(FIT)];held=records[len(FIT):];A=np.stack([r['margin']for r in fit]);M=np.stack([r['eligible']for r in fit]);B=np.stack([r['margin']for r in held]);H=np.stack([r['eligible']for r in held]);D=A.shape[1];assert len(A)==len(FIT_LABELS)==8 and len(B)==len(HELD_LABELS)==8
 # A valid interval must separate both source contexts and both fit forms,
 # only on eligible actual comparator observations, with bounded local offset.
 options=[]
 for axis in (0,1):
  row=[]
  for cell in range(D):
   if not M[:,cell].all():continue
   for sign in (0,1):
    pos=A[FIT_LABELS[:,axis]==sign,cell];neg=A[FIT_LABELS[:,axis]!=sign,cell];lo=max(0.,-float(pos.min())+1e-5);hi=min(.25,-float(neg.max())-1e-5)
    if lo<hi:row.append(dict(cell=cell,sign=sign,offset=(lo+hi)/2,width=hi-lo))
  options.append(sorted(row,key=lambda a:(-a['width'],a['cell'],a['sign'])))
 pairs=[(a,b)for a in options[0]for b in options[1]if a['cell']!=b['cell']];chosen=max(pairs,key=lambda ab:(min(x['width']for x in ab),sum(x['width']for x in ab),-ab[0]['cell'],-ab[1]['cell']))if pairs else None
 def patterned(E,eligible,offset):return ((E+offset)>0)&eligible
 def evaluate(off,chosen):
  if chosen is None:return None
  result={};
  for name,E,mask,labels in [('fit',A,M,FIT_LABELS),('held',B,H,HELD_LABELS)]:
   bits=patterned(E,mask,off);pred=np.stack([np.where(bits[:,r['cell']],r['sign'],1-r['sign'])for r in chosen],axis=1);result[name]=dict(correct=(pred==labels).sum(0).tolist(),distinct=len(set(x.tobytes()for x in bits)),mean_crossings=float(bits.sum(1).mean()),coverage=[int(mask[:,r['cell']].sum())for r in chosen],per_context=[[int(np.sum((pred[:,a]==labels[:,a])&(labels[:,1-a]==c)))for c in (0,1)]for a in (0,1)])
  return result
 offset=np.zeros(D);controls={};gate=False
 if chosen:
  for r in chosen:offset[r['cell']]=r['offset']
  swapped=offset.copy();i,j=[r['cell']for r in chosen];swapped[[i,j]]=swapped[[j,i]];controls['heterogeneous']=evaluate(offset,chosen);controls['swapped']=evaluate(swapped,chosen);controls['zero']=evaluate(np.zeros(D),chosen)
  # Strong scalar comparison: optimize on fit only, including best two distinct
  # cell choices/orientations at each feasible global offset. Budget <=8.
  shifts=sorted(set([0.,.25]+[min(.25,max(0.,-float(x)+1e-5)) for x in A[M] if -.25<=x<=0]));best=None
  for sh in shifts:
   bits=patterned(A,M,np.full(D,sh))
   if bits.sum(1).mean()>8:continue
   opts=[]
   for axis in (0,1):
    row=[]
    for cell in range(D):
     if not M[:,cell].all():continue
     for sign in (0,1):
      pred=np.where(bits[:,cell],sign,1-sign);row.append((int(np.sum(pred==FIT_LABELS[:,axis])),cell,sign))
    opts.append(sorted(row,key=lambda v:(-v[0],v[1],v[2]))[:3])
   for a in opts[0]:
    for b in opts[1]:
     if a[1]==b[1]:continue
     key=(min(a[0],b[0]),a[0]+b[0],-sh,-a[1],-b[1]);
     if best is None or key>best[0]:best=(key,sh,[dict(cell=a[1],sign=a[2]),dict(cell=b[1],sign=b[2])])
  if best:controls['uniform_fit']=evaluate(np.full(D,best[1]),best[2]);controls['uniform_fit']['shift']=best[1];controls['uniform_fit']['cells']=best[2]
  h=controls['heterogeneous']['held'];gate=min(h['correct'])>=6 and h['mean_crossings']<=8 and (not best or min(h['correct'])>min(controls['uniform_fit']['held']['correct'])) and min(h['correct'])>min(controls['swapped']['held']['correct'])
 return dict(pin=pin,physical_ticks=ticks,fit_possible_cells=[len(x)for x in options],chosen=chosen,offsets=offset.tolist(),controls=controls,gate=bool(gate),source_receipts=[dict(source=r['source'],tick=r['tick'],onset_frames=r['onset_frames'],margin_sha=sha256(r['margin'].astype('<f4').tobytes()).hexdigest(),eligible=int(r['eligible'].sum()),spikes=int(r['spikes'].sum()))for r in records])

def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint);a.out.write_text(json.dumps(dict(scope='P295_factor_cell_calibration',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()

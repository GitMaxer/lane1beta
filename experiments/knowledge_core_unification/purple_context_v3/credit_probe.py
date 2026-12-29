"""P03b: native local credit protection on transient training-only evidence."""
import argparse,json,random,tempfile,shutil,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import run as r
import ziwago.cortex.spiking_language as sl
p2=r.p2
SOURCE={4041:(('Gina','giver',('Bruno','Talia','Hector')),('Victor','receiver',('Mila','Omar','Inez'))),4043:(('Alina','giver',('Damon','Fiona','Boris')),('Cedric','receiver',('Mara','Ruben','Luca')))}
TEACHER={4041:(('silver','yellow','white'),('orange','black','brown')),4043:(('amber','violet','green'),('red','blue','purple'))}
p2.SOURCE.update(SOURCE);p2.TEACHER.update(TEACHER)
MODES=('stock','projection','dose')
class LocalCredit:
 def __init__(self,l,mode):
  self.loop=l;self.mode=mode;self.bank=[];self.records=[]
  self.original=sl._update_projector
 def call(self,W,x,e,gain,**kw):
  assert W is self.loop.w_projector and x.ndim==1 and e.ndim==1 and tuple(W.shape)==(len(x),len(e))
  assert kw.get('optimizer','sgd')=='sgd'and kw.get('weight_decay',0.)==0.
  assert torch.isfinite(x).all()and torch.isfinite(e).all()
  assert torch.count_nonzero(e>0).item()==1
  t=int(e.argmax());xs=x.detach().clone()
  prior=[(v,i)for v,i in self.bank if i!=t]
  old=torch.stack([q[0]for q in prior])if prior else None
  if prior:
   _,sigma,vh=torch.linalg.svd(old.double(),full_matrices=False)
   basis=vh[sigma>1e-5];res=xs.double()-basis.T@(basis@xs.double())
   z=res.to(xs);norm_ratio=min(1.,float(z.norm()/xs.norm()))
   if float(z.norm())>float(xs.norm())*(1+1e-6):raise RuntimeError('projection increased native feature norm')
   before=old@W
  else:
   z=xs;norm_ratio=1.;basis=None;before=None
  candidate=z if self.mode=='projection' else xs*norm_ratio if self.mode=='dose'else xs
  ret=self.original(W,candidate,e,gain,**kw)
  if prior:
   after=old@W;delta=after-before;max_drift=float(delta.abs().max())
   max_dot=float((old@candidate).abs().max())
  else:max_drift=max_dot=0.
  post=xs@W;value=float(post[t]);other=post.clone();other[t]=-torch.inf
  qualified=value>float(other.max())
  if qualified and len(self.bank)<8:self.bank.append((xs,t))
  self.records.append(dict(protected=len(prior),rank=int(len(basis))if basis is not None else 0,norm_ratio=norm_ratio,actual_norm_ratio=float(candidate.norm()/xs.norm()),max_abs_protected_logit_drift=max_drift,max_abs_protected_dot=max_dot,locally_qualified=qualified,bank_size=len(self.bank),applied_norm=float(ret[1])))
  return ret

def run(seed,assets,mode):
 assert p2.runtime_source_sha256()==p2.RUNTIME
 for k,v in p2.PUBLIC.items():assert p2.hf(assets/'data/gpt2'/k)==v
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic()
 with tempfile.TemporaryDirectory(prefix='purple-p03-credit-')as tmp:
  root=Path(tmp);dst=root/'data/gpt2';dst.mkdir(parents=True)
  for n in p2.PUBLIC:shutil.copyfile(assets/'data/gpt2'/n,dst/n)
  c=p2.Flat(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=True)
  try:
   c.spiking_language_loop.ensure_tokens(list(range(50257)));c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False;c.apical_feedback_enabled=False
   reg=p2.Registry();src=[p2.source(c,e,reg)for e in p2.events(seed)];ro=c.dendritic_plateau_readout;scope=p2.PilotScope(ro,reg,capacity=8);bank=p2.capture_bank(ro);assert len(bank.w_ca3_attractors)==0;rows=()
   for s in src:p2.truth(c,seed,s)
   try:
    for s in src:
     if s['event'].source_id not in ('0:0:train','1:0:train'):continue
     stage=scope.stage(ro,bank,rows,s['receipt'],s['q'].numpy().copy(),s['content'],[],1.)
     assert stage is not None and stage.status=='APPEND'and scope.validate_stage(ro,bank,rows,stage)
     bank,rows=stage.bank,stage.rows
    for k in p2.FIELDS:setattr(ro,k,getattr(bank,k).clone())
    assert len(rows)==2
    aa=[s for s in src if s['event'].source_id.split(':')[1]in ('0','1')];at=[s for s in aa if s['event'].split=='train'];ah=[s for s in aa if s['event'].split=='held']
    credit=LocalCredit(c.spiking_language_loop,mode)
    panels={'initial':r.panel(c,scope,rows,ah,'joint',seed,mode+':initial')};lessons=[]
    for i,s in enumerate(p2.schedule(at,1)):
     n=len(credit.records)
     with p2.hook(sl,'_update_projector',credit.call):
      z,_=r.run_call(c,scope,rows,s,'joint',seed,True,wave=1)
     z['credit']=credit.records[n:];assert len(z['credit'])==z['updates'];lessons.append(z)
     if i+1 in (1,2,4):name='L'+str(i+1);panels[name]=r.panel(c,scope,rows,ah,'joint',seed,mode+':'+name)
    return dict(seed=seed,mode=mode,panels=panels,lessons=lessons,credit=credit.records,wall=time.monotonic()-start)
   finally:scope.close()
  finally:c.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SOURCE,required=True);p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert not a.out.exists()
 d=run(a.seed,a.assets,a.mode);a.out.write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.mode,p2.hf(a.out),flush=True)

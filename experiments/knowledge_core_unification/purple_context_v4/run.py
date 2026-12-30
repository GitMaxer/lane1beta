"""P04a: causal compensated native rank-one projection on qualified local read."""
import argparse,hashlib,importlib.util,json,random,tempfile,shutil,time,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import ziwago.cortex.spiking_language as sl
p3path=Path(__file__).resolve().parents[1]/'purple_context_v3'
sys.path.insert(0,str(p3path))
spec=importlib.util.spec_from_file_location('purple_p03_native',p3path/'run.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
p2=r.p2
SOURCE={4051:(('Amara','giver',('Leon','Ilya','Noah')),('Viktor','receiver',('Rina','Dario','Alba'))),4053:(('Tara','giver',('Sven','Milo','Nora')),('Marco','receiver',('Iris','Emil','Zoya')))}
TEACHER={4051:(('pink','gold','navy'),('green','brown','white')),4053:(('blue','amber','coral'),('red','silver','plum'))}
p2.SOURCE.update(SOURCE);p2.TEACHER.update(TEACHER)
MODES=('stock','projection','compensated','dose')
CAP=3.;NORMCAP=1.5
def scale_for(ratio):
 if not math_isfinite(ratio)or not 0<=ratio<=1.00001:raise ValueError('bad residual ratio')
 if ratio<=1e-8:return 1.
 d=min(1.,ratio)
 return min(CAP,1./(d*d),NORMCAP/d)
def math_isfinite(x):return bool(np.isfinite(x))
class Credit:
 def __init__(self,l,mode):
  self.loop=l;self.mode=mode;self.bank={};self.records=[];self.original=sl._update_projector;self.key=None;self.position=None;self.teacher=None
 def bind_lesson(self,key):self.key=key
 def learn_wrapper(self,original):
  def learn(out,target,*a,**kw):
   assert self.key is not None and self.position is None
   self.position=0 if out.language_onset else 1;self.teacher=int(self.loop.token_to_col[int(target)])
   try:return original(out,target,*a,**kw)
   finally:self.position=None;self.teacher=None
  return learn
 def call(self,W,x,e,gain,**kw):
  assert self.key is not None and self.position in (0,1) and self.teacher is not None
  assert W is self.loop.w_projector and x.ndim==1 and e.ndim==1 and tuple(W.shape)==(len(x),len(e))
  assert kw.get('optimizer','sgd')=='sgd' and kw.get('weight_decay',0.)==0.
  assert torch.isfinite(x).all()and torch.isfinite(e).all()and float(x.norm())>0
  assert torch.count_nonzero(e>0).item()==1 and int(e.argmax())==self.teacher
  t=self.teacher;xs=x.detach().clone();prior=[(v,i)for v,i in self.bank.values()if i!=t]
  old=torch.stack([q[0]for q in prior])if prior else None
  if prior:
   _,sigma,vh=torch.linalg.svd(old.double(),full_matrices=False)
   basis=vh[sigma>1e-5];z=(xs.double()-basis.T@(basis@xs.double())).to(xs)
   ratio=float(z.norm()/xs.norm());assert ratio<=1.00001
   before=old@W
  else:z=xs;ratio=1.;basis=None;before=None
  a=scale_for(ratio)
  if self.mode=='stock':cand=xs
  elif self.mode=='projection':cand=z
  elif self.mode=='compensated':cand=z*a
  else:cand=xs*(float(z.norm()*a/xs.norm()))
  actual_ratio=float(cand.norm()/xs.norm());assert actual_ratio<=NORMCAP+2e-6
  leverage=float(xs@cand)/float(xs@xs)
  # Original native SLL call. Geometry and inference do not see credit memory.
  ret=self.original(W,cand,e,gain,**kw)
  if prior:
   after=old@W;delta=after-before;max_drift=float(delta.abs().max());max_dot=float((old@cand).abs().max())
  else:max_drift=max_dot=0.
  post=xs@W;value=float(post[t]);other=post.clone();other[t]=-torch.inf
  qualified=value>float(other.max());key=(self.key,self.position);insert=False
  if qualified and key not in self.bank:
   assert len(self.bank)<12
   self.bank[key]=(xs,t);insert=True
  self.records.append(dict(position=self.position,protected=len(prior),rank=int(len(basis))if basis is not None else 0,residual_ratio=ratio,comp_scale=a,actual_norm_ratio=actual_ratio,self_leverage=leverage,max_abs_protected_logit_drift=max_drift,max_abs_protected_dot=max_dot,locally_qualified=qualified,inserted=insert,bank_size=len(self.bank),applied_norm=float(ret[1])))
  return ret
def train(c,scope,rows,s,seed,credit,wave):
 credit.bind_lesson(s['event'].source_id);n=len(credit.records);l=c.spiking_language_loop
 with p2.hook(l,'learn',credit.learn_wrapper(l.learn)),p2.hook(sl,'_update_projector',credit.call):
  z,_=r.run_call(c,scope,rows,s,'joint',seed,True,wave=wave)
 z['credit']=credit.records[n:];assert len(z['credit'])==z['updates']
 return z
def run(seed,assets,mode,smoke=False):
 assert p2.runtime_source_sha256()==p2.RUNTIME
 for k,v in p2.PUBLIC.items():assert p2.hf(assets/'data/gpt2'/k)==v
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic()
 with tempfile.TemporaryDirectory(prefix='purple-p04-')as tmp:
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
    aa=[s for s in src if s['event'].source_id.split(':')[1]in ('0','1')];bb=[s for s in src if s['event'].source_id.split(':')[1]=='2']
    at=[s for s in aa if s['event'].split=='train'];ah=[s for s in aa if s['event'].split=='held']
    bt=[s for s in bb if s['event'].split=='train'];bh=[s for s in bb if s['event'].split=='held']
    credit=Credit(c.spiking_language_loop,mode)
    if smoke:
     z=train(c,scope,rows,at[0],seed,credit,1);print('SMOKE',z['updates'],z['credit'],flush=True)
     e=r.panel(c,scope,rows,ah[:1],'joint',seed,'smoke');return dict(smoke=True,train=z,panel=e)
    panels={'initial':r.panel(c,scope,rows,ah,'joint',seed,mode+':initial')};lessons=[]
    for rnd in range(1,5):
     for s in p2.schedule(at,rnd):
      z=train(c,scope,rows,s,seed,credit,rnd);lessons.append(z)
      if len(lessons)in (1,2,4):name='L'+str(len(lessons));panels[name]=r.panel(c,scope,rows,ah,'joint',seed,mode+':'+name)
     print(seed,mode,'round',rnd,'updates',sum(x['updates']for x in lessons),'bank',len(credit.bank),flush=True)
     if rnd==2:panels['A2']=r.panel(c,scope,rows,ah,'joint',seed,mode+':A2')
    panels['A4']=r.panel(c,scope,rows,ah,'joint',seed,mode+':A4')
    gate=not any(x['exact']for x in panels['initial']['rows'])and all(x['eventful']for x in panels['initial']['rows'])and all(x['exact']for x in panels['A4']['rows'])
    b_lessons=[]
    if gate:
     panels['B0']=r.panel(c,scope,rows,bh,'joint',seed,mode+':B0')
     for rnd in range(1,3):
      for s in p2.schedule(bt,rnd):b_lessons.append(train(c,scope,rows,s,seed,credit,4+rnd))
     panels['A_after_B']=r.panel(c,scope,rows,ah,'joint',seed,mode+':A_after_B');panels['B2']=r.panel(c,scope,rows,bh,'joint',seed,mode+':B2')
    u=p2.source(c,p2.event('unknown','held',1,'Unknown','Una','giver'),reg)
    with p2.ReadLease(ro,scope,rows)as lease:
     dec=lease.cleanup(ro,u['event'].prompt,u['receipt'],u['q'],ro._compute_cortical_sdr2048(u['content'],normalize=False));assert not dec.authority
    s=ah[0];reg.revoke(s['partner'].occurrence_id);assert not reg.current(s['partner'])and reg.current(s['receipt'])
    neg=dict(unknown_refused=not dec.authority,revoked_partner_refused=not reg.current(s['partner']))
    return dict(seed=seed,mode=mode,gate=gate,panels=panels,lessons=lessons,B_lessons=b_lessons,negative=neg,credit=credit.records,source_only_bank=True,wall=time.monotonic()-start)
   finally:scope.close()
  finally:c.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SOURCE,required=True);p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 assert not a.out.exists()
 d=run(a.seed,a.assets,a.mode,a.smoke);a.out.write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.mode,p2.hf(a.out),flush=True)

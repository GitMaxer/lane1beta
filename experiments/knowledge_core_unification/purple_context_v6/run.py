"""P06 margin-bounded local native credit on exactly replayed acquired A."""
import argparse,importlib.util,json,random,tempfile,shutil,time,sys,math
from pathlib import Path
import numpy as np
import torch
import ziwago.cortex.spiking_language as sl
HERE=Path(__file__).resolve().parent
p4dir=HERE.parent/'purple_context_v4';sys.path.insert(0,str(p4dir))
spec=importlib.util.spec_from_file_location('purple_p04_window',p4dir/'window_probe.py')
w4=importlib.util.module_from_spec(spec);spec.loader.exec_module(w4)
p4=w4.p4;p2=p4.p2;r=p4.r
MODES=('hard','margin','dose');SEED=4063;TOL=2e-5
def normed(x):return json.loads(json.dumps(x,allow_nan=False))
def margins(s,t):
 v=s[t]-s;v[t]=torch.inf;return v
def release_bound(before,old,targets,parallel,e,gain,floors):
 # Original full logits, all 50,256 rivals for each protected direction.
 upper=1.;effective=[];below=0
 for scores,read,t,floor in zip(before,old,targets,floors):
  m=margins(scores.double().clone(),t);m0=float(m.min())
  below+=int(m0<floor-TOL);f=min(m0,floor);effective.append(f)
  diff=e[t].double()-e.double()
  slope=float(gain)*(read.double()@parallel.double())*diff
  harmful=slope< -1e-12
  if bool(harmful.any()):
   b=(m[harmful]-f)/(-slope[harmful]);upper=min(upper,max(0.,float(b.min())))
 lam=1. if upper>=1. else .9*max(0.,upper)
 return lam,effective,below

class MarginCredit(p4.Credit):
 def __init__(self,l,mode,A):
  super().__init__(l,'compensated');self.variant=mode;self.bank=dict(A.bank);self.floors={}
  for k,(x,t)in self.bank.items():
   m=float(margins((x@l.w_projector).detach().clone(),t).min());self.floors[k]=.5*m if m>0 else m
 def call(self,W,x,e,gain,**kw):
  assert self.key is not None and self.position in (0,1) and self.teacher is not None
  assert W is self.loop.w_projector and x.ndim==1 and e.ndim==1 and tuple(W.shape)==(len(x),len(e))
  assert kw.get('optimizer','sgd')=='sgd' and kw.get('weight_decay',0.)==0.
  assert torch.isfinite(x).all()and torch.isfinite(e).all()and float(x.norm())>0 and float(gain)>0
  assert torch.count_nonzero(e>0).item()==1 and int(e.argmax())==self.teacher
  t=self.teacher;xs=x.detach().clone();prior=[(k,v,i)for k,(v,i)in self.bank.items()if i!=t]
  old=torch.stack([q[1]for q in prior])if prior else None
  if prior:
   _,sigma,vh=torch.linalg.svd(old.double(),full_matrices=False)
   basis=vh[sigma>1e-5];z=(xs.double()-basis.T@(basis@xs.double())).to(xs)
   ratio=float(z.norm()/xs.norm());assert ratio<=1.00001
   parallel=xs-z;before=old@W;targets=[q[2]for q in prior];floors=[self.floors[q[0]]for q in prior]
   lam,effective,below=release_bound(before,old,targets,parallel,e,gain,floors)
   # Joint norm and self-leverage budgets, same global fixed cap as P04.
   plen=float(parallel.norm()/xs.norm());d=max(ratio,1e-8)
   cap=math.sqrt(max(0.,p4.NORMCAP**2-lam*lam*plen*plen))/d
   want=max(0.,1.-lam*plen*plen)/(d*d);scale=min(p4.CAP,want,cap)
   if ratio<=1e-8:scale=1.
   v=z*scale+parallel*lam
   # Direct predicted full margin check from actual current weight scores;
   # exact native returned update checked again after it has really executed.
   pred=before.double()+float(gain)*(old.double()@v.double())[:,None]*e.double()[None,:]
   fail=any(float(margins(pred[i].clone(),q).min())<effective[i]-TOL for i,q in enumerate(targets))
   if fail or float(v.norm()/xs.norm())>p4.NORMCAP+2e-6:
    lam=0.;scale=p4.scale_for(ratio);v=z*scale;fallback=True
   else:fallback=False
  else:
   z=xs;ratio=1.;basis=None;before=None;targets=[];effective=[];below=0;lam=0.;scale=1.;fallback=False;v=xs
  cand=v if self.variant=='margin' else xs*float(v.norm()/xs.norm())
  ar=float(cand.norm()/xs.norm());assert ar<=p4.NORMCAP+2e-6
  leverage=float(xs@cand)/float(xs@xs)
  ret=self.original(W,cand,e,gain,**kw)
  if prior:
   after=old@W;drift=float((after-before).abs().max());dots=float((old@cand).abs().max())
   violations=[max(0.,effective[i]-float(margins(after[i].detach().clone(),q).min()))for i,q in enumerate(targets)]
   viol=sum(v>TOL for v in violations);max_viol=max(violations)
  else:drift=dots=0.;viol=0;max_viol=0.
  post=xs@W;m=float(margins(post.detach().clone(),t).min());qualified=m>0;key=(self.key,self.position);insert=False
  if qualified and key not in self.bank:
   assert len(self.bank)<12
   self.bank[key]=(xs,t);self.floors[key]=.5*m;insert=True
  self.records.append(dict(position=self.position,protected=len(prior),rank=int(len(basis))if basis is not None else 0,residual_ratio=ratio,comp_scale=scale,parallel_release=lam,actual_norm_ratio=ar,self_leverage=leverage,max_abs_protected_logit_drift=drift,max_abs_protected_dot=dots,locally_qualified=qualified,inserted=insert,bank_size=len(self.bank),applied_norm=float(ret[1]),floor_preexisting_below=below,floor_violations=viol,max_floor_violation=max_viol,fallback=fallback))
  return ret

def run(assets,prior,mode):
 seed=SEED;assert p2.runtime_source_sha256()==p2.RUNTIME
 for k,v in p2.PUBLIC.items():assert p2.hf(assets/'data/gpt2'/k)==v
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic()
 with tempfile.TemporaryDirectory(prefix='purple-p06-')as tmp:
  root=Path(tmp);dst=root/'data/gpt2';dst.mkdir(parents=True)
  for n in p2.PUBLIC:shutil.copyfile(assets/'data/gpt2'/n,dst/n)
  c=p2.Flat(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=True)
  try:
   c.spiking_language_loop.ensure_tokens(list(range(50257)));c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False;c.apical_feedback_enabled=False
   c.life.cfg.language_full_window=True;c.life.cfg.validate_controls();assert c.life.cfg.ticks_per_token==4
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
    A=p4.Credit(c.spiking_language_loop,'compensated');panels={'initial':r.panel(c,scope,rows,ah,'joint',seed,mode+':initial')};lessons=[]
    assert normed(panels['initial'])==prior['panels']['initial'],'initial owner replay receipts differ'
    for rnd in range(1,5):
     for s in p2.schedule(at,rnd):
      z=p4.train(c,scope,rows,s,seed,A,rnd)
      assert normed(z)==prior['lessons'][len(lessons)],('A lesson mismatch',len(lessons))
      lessons.append(z)
      if len(lessons)in (1,2,4):name='L'+str(len(lessons));panels[name]=r.panel(c,scope,rows,ah,'joint',seed,mode+':'+name);assert normed(panels[name])==prior['panels'][name]
     if rnd==2:panels['A2']=r.panel(c,scope,rows,ah,'joint',seed,mode+':A2');assert normed(panels['A2'])==prior['panels']['A2']
    panels['A4']=r.panel(c,scope,rows,ah,'joint',seed,mode+':A4')
    assert normed(panels['A4'])==prior['panels']['A4']and all(x['exact']for x in panels['A4']['rows'])
    print(mode,'EXACT A REPLAY',len(lessons),flush=True)
    panels['B0']=r.panel(c,scope,rows,bh,'joint',seed,mode+':B0')
    assert normed(panels['B0'])==prior['panels']['B0']and all(x['eventful']and not x['exact']for x in panels['B0']['rows'])
    credit=A if mode=='hard' else MarginCredit(c.spiking_language_loop,mode,A)
    b_lessons=[]
    for rnd in range(1,9):
     for s in p2.schedule(bt,rnd):
      z=p4.train(c,scope,rows,s,seed,credit,4+rnd)
      if mode=='hard'and len(b_lessons)<len(prior['B_lessons']):assert normed(z)==prior['B_lessons'][len(b_lessons)],'hard B replay mismatch'
      b_lessons.append(z)
     if rnd in (2,4,8):
      panels['A_after_B'+str(rnd)]=r.panel(c,scope,rows,ah,'joint',seed,mode+':A_after_B'+str(rnd));panels['B'+str(rnd)]=r.panel(c,scope,rows,bh,'joint',seed,mode+':B'+str(rnd))
      if mode=='hard'and rnd==2:
       assert normed(panels['A_after_B2'])==prior['panels']['A_after_B']and normed(panels['B2'])==prior['panels']['B2']
    return dict(seed=seed,mode=mode,verified_A_replay=True,verified_hard_B2_replay=mode=='hard',panels=panels,lessons=lessons,B_lessons=b_lessons,source_only_bank=True,wall=time.monotonic()-start)
   finally:scope.close()
  finally:c.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert not a.out.exists()
 d=run(a.assets,json.loads(a.prior.read_text()),a.mode);a.out.write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.mode,p2.hf(a.out),flush=True)

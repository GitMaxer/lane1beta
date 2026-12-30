"""Detached EOS-only phase-separation certificate on exact physical read rows."""
import argparse,base64,json,hashlib,gzip,math,collections
from pathlib import Path
import numpy as np
EOS=50256
def req(v,m):
 if not v:raise RuntimeError(m)
def read(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open()) as f:
  for l in f:yield json.loads(l)
def unpack(t):
 b=base64.b64decode(t['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(t['dtype']))
 req(hashlib.sha256(b).hexdigest()==t['sha256'] and a.size==math.prod(t['shape']) and np.isfinite(a).all(),'verified read')
 return a.astype(np.float64)
def scope(p):
 groups=collections.defaultdict(list);terminal=None
 for z in read(p):
  if z['stage']=='terminal':terminal=z
  if z['stage']!='panel' or z.get('tag')not in ('final-A','final-B'):continue
  want=z['expected'][0];ds={e['pos']:e for e in z['events']if e['stage']=='decoder_component'}
  for r in z['ranks']:
   pos=r['position'];qual=(pos==0 or pos==1 and r['prefix']==[want]);eventful=r['eventful']
   if not qual or not eventful:continue
   req(pos in ds and r['native_linear_max_abs_error']<=2e-6,'physical linear score/read receipt')
   v=unpack(ds[pos]['read']);req(v.shape==(516,) and np.linalg.norm(v)>0,'516D physical read')
   b=base64.b64decode(r['score_f32_b64'],validate=True);s=np.frombuffer(b,dtype='<f4').astype(np.float64)
   req(len(s)==50257 and np.isfinite(s).all() and hashlib.sha256(b).hexdigest()==r['score_f32_sha256'] and np.argmax(s)==r['winner'],'actual full score hash and winner')
   target=want if pos==0 else EOS
   groups[z['credit_arm']].append(dict(key=z['key'],tag=z['tag'],split=z['split'],phase='ONSET'if pos==0 else'STOP',target=target,read=v,score=s))
 req(terminal and terminal['status']=='COMPLETE','complete actual published owner')
 return groups
def fit(rows):
 onset=[z for z in rows if z['split']=='train'and z['phase']=='ONSET'];stop=[z for z in rows if z['split']=='train'and z['phase']=='STOP']
 req(len(onset)==32 and len(stop)>0,'32 actual train first and nonempty true prefix stops')
 X=np.stack([z['read']for z in onset]);Y=np.stack([z['read']for z in stop]);_,sv,V=np.linalg.svd(X,full_matrices=False)
 rank=int((sv>sv[0]*1e-6).sum());Q=V[:rank].T;R=Y-(Y@Q)@Q.T
 # Halfspace R d >= b. Dykstra/Hildreth dual coordinate ascent; deterministic.
 b=np.array([max(z['score'][:EOS])-z['score'][EOS]+.1 for z in stop])
 norms=(R*R).sum(1);zero=norms<1e-14
 d=np.zeros(X.shape[1]);alpha=np.zeros(len(R));iters=0
 if not np.any(zero&(b>1e-7)):
  for k in range(10000):
   old=d.copy()
   for i in range(len(R)):
    if zero[i]:continue
    ai=max(0.,alpha[i]+(b[i]-float(R[i]@d))/norms[i]);d+=(ai-alpha[i])*R[i];alpha[i]=ai
   iters=k+1
   if np.linalg.norm(d-old)<1e-10 and np.max(b-R@d)<=1e-7:break
 violation=float(max(0,(b-R@d).max()));null=float(np.max(np.abs(X@d)))
 feasible=violation<=1e-6 and null<=1e-6
 # Baseline constant EOS boost selected only using same train STOP constraints.
 shift=float(max(0.,b.max()))
 results={}
 for name in ('native','constant','phase_null'):
  data=collections.defaultdict(list)
  for z in rows:
   s=z['score'];v=z['read'];t=z['target'];delta=0. if name=='native' else shift if name=='constant'else float(v@d)
   new=s.copy();new[EOS]+=delta
   data[(z['split'],z['phase'])].append(dict(key=z['key'],tag=z['tag'],target=t,native_winner=int(s.argmax()),winner=int(new.argmax()),correct=bool(new.argmax()==t),native_correct=bool(s.argmax()==t),EOS_delta=delta,margin=float(new[t]-np.max(np.delete(new,t)))))
  results[name]={'/'.join(k):dict(n=len(v),correct=sum(x['correct']for x in v),native_correct=sum(x['native_correct']for x in v),cases=v)for k,v in data.items()}
 e=(R*R).sum(1)/(Y*Y).sum(1)
 return dict(train_onsets=len(onset),train_stops=len(stop),train_onset_rank=rank,stop_residual_energy_median=float(np.median(e)),stop_residual_energy_min=float(e.min()),stop_residual_energy_max=float(e.max()),fit_iterations=iters,feasible=feasible,max_violation=violation,max_train_onset_delta=null,delta_norm=float(np.linalg.norm(d)),constant_shift=shift,results=results)
def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 result={}
 for p in a.paths:
  for arm,rows in scope(p).items():
   result[f'{p.parent.parent.name}:{p.stem}:{arm}']=fit(rows)
 a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()

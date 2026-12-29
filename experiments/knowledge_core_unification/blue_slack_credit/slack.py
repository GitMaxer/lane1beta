"""Detached old-margin slack allocator on actual train-only native reads and scores."""
import argparse,base64,gzip,hashlib,json,math,statistics
from pathlib import Path
import numpy as np
from protection_geometry import rows as actual_reads
from diagnose import req
def raw(path):
 with gzip.open(path,'rt')as f:return [json.loads(l)for l in f]
def score(r):
 b=base64.b64decode(r['score_f32_b64'],validate=True);req(hashlib.sha256(b).hexdigest()==r['score_f32_sha256'],'actual score receipt')
 a=np.frombuffer(b,dtype='<f4').astype(np.float64);req(a.shape==(50257,)and np.isfinite(a).all(),'actual full vocabulary');return a
def read_phase(z):
 out=[]
 for p,x in actual_reads(z):
  rr=z['ranks'][0 if p=='first'else 1];req(rr['winner']==rr['target'] and rr['eventful'],'genuine correct train first/STOP')
  out.append((z['key'],p,x,score(rr),int(rr['target'])))
 return out
def one(path):
 r=raw(path);req(r[-1]['status']=='COMPLETE','qualified source')
 a=[z for z in r if z['stage']=='panel'and z['tag']=='post-A'and z['split']=='train'];b=[z for z in r if z['stage']=='panel'and z['tag']=='final-B'and z['split']=='train']
 req(len(a)==len(b)==16 and all(z['exact']for z in a+b),'qualified train-only actual read inventory')
 A=[q for z in a for q in read_phase(z)];B=[q for z in b for q in read_phase(z)];req(len(A)==len(B)==32,'full train read inventory')
 X=np.stack([q[2]for q in A]);scores=np.stack([q[3]for q in A]);target=np.array([q[-1]for q in A]);idx=np.arange(len(A))
 _,sv,V=np.linalg.svd(X,full_matrices=False);rank=int((sv>sv[0]*1e-6).sum());Q=V[:rank,:].T
 initial=scores[idx,target,None]-scores;initial[idx,target]=0.
 req(np.all(initial>=0)and all(np.argmax(s)==t for s,t in zip(scores,target)),'old actual full-vocab margins')
 # Maintain at least half the actual initial per-competitor margin; exact
 # constraint calculation uses all columns, not just EOS or selected outputs.
 floor=.5*initial
 output={};GAIN=.1
 for mode in ('stock','protected','compensated','slack','slack_compensated'):
  s=scores.copy();trace=[]
  for repeat in range(3):
   for k,phase,x,logits,t in B:
    e=np.exp(logits-logits.max());e/=e.sum();e=-e;e[t]+=1
    p=Q@(Q.T@x);res=x-p;ratio=np.linalg.norm(res)/np.linalg.norm(x)
    alpha=0.;scale=1.
    if mode=='stock':y=x;alpha=1.
    elif mode=='protected':y=res
    elif mode=='compensated':
     scale=min(1.5,1/max(ratio,1e-300));y=res*scale
    else:
     # Find admissible protected + parallel direction based on actual OLD
     # scores at fixed reference reads. Orthogonal residual has zero effect
     # on exact reference margins. No known B target from heldout is used.
     margin=s[idx,target,None]-s;slack=margin-floor
     drift=GAIN*(X@p)[:,None]*(e[target,None]-e[None,:])
     valid=drift < -1e-12
     cap=float(np.min(np.maximum(slack[valid],0)/(-drift[valid]))) if valid.any() else math.inf
     if mode=='slack_compensated':
      # Conservative reserve when adding stock-norm bounded compensation:
      # choose alpha under maximum possible 1.5 multiplier.
      alpha=min(1.,.98*cap/1.5)
      y=res+alpha*p;scale=min(1.5,np.linalg.norm(x)/max(np.linalg.norm(y),1e-300));y*=scale
     else:alpha=min(1.,.98*cap);y=res+alpha*p
    req(np.linalg.norm(y)<=np.linalg.norm(x)*(1+1e-8),'no update norm amplification')
    s+=GAIN*(X@y)[:,None]*e[None,:];margin=s[idx,target,None]-s
    if mode.startswith('slack'):req(np.min(margin-floor)>-1e-8,'old full-vocab margin floor violated')
    trace.append(dict(repeat=repeat,key=k,phase=phase,alpha=alpha,scale=scale,residual_ratio=ratio,read_norm=float(np.linalg.norm(y)),alignment=float(x@y/(x@x)),actual_fixed_reference_correct=int((s.argmax(1)==target).sum()),margin_floor_min=float((margin-floor).min()),old_score_drift=float(np.linalg.norm(s-scores))))
  output[mode]=dict(steps=len(trace),old_train_reference_correct=trace[-1]['actual_fixed_reference_correct'],minimum_old_reference_correct=min(z['actual_fixed_reference_correct']for z in trace),old_score_drift=trace[-1]['old_score_drift'],mean_alignment=statistics.mean(z['alignment']for z in trace),mean_alpha=statistics.mean(z['alpha']for z in trace),min_alpha=min(z['alpha']for z in trace),positive_alpha=sum(z['alpha']>1e-8 for z in trace),full_alpha=sum(z['alpha']>=1-1e-8 for z in trace),all_vocab_margin_floor_preserved=all(z['margin_floor_min']>=-1e-8 for z in trace),receipts=trace)
 return dict(seed=r[0]['seed'],source=r[0]['source'],rank=rank,old_reads=len(A),new_reads=len(B),simulated_repeated_observed_reads=96,actual_native_updates=0,source_policy='actual train-only reads/scores; fixed B-terminal diagnostic cross-entropy, constant diagnostic gain; not live teacher or owner fitting',arms=output)
def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d={p.name+'-'+str(i):one(p)for i,p in enumerate(a.paths)}
 a.out.write_text(json.dumps(d,indent=2,allow_nan=False))
 for name,z in d.items():
  print(name,z['seed'],[(k,v['old_train_reference_correct'],round(v['mean_alignment'],5),round(v['mean_alpha'],5),v['all_vocab_margin_floor_preserved'])for k,v in z['arms'].items()])
if __name__=='__main__':main()

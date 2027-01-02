"""Witnessed distribution credit from actual native pre-tree OU mean/SD.
Common innovation interval overlap is an expected event statistic, not an
emitted spike or an exact recurrent gradient. Only actual witnessed cells
can propose credit; independent physical CAL/HELD remains authoritative.
"""
from __future__ import annotations
import math
import numpy as np
from receptor import Receiver,DIM,normal_residual
from consolidation import metabolic_budget
from eligibility import truncated_delta
from pair_local import observed

def probability(mu,sd,opened):
 m=np.asarray(mu,float);s=np.asarray(sd,float);o=np.asarray(opened,bool)
 if not m.shape==s.shape==o.shape or not np.isfinite(np.r_[m,s]).all() or np.any(s<0):raise ValueError('OU distribution ABI')
 # A deterministic cell has no smooth probability derivative.
 x=np.divide(m,s,out=np.zeros_like(m),where=s>1e-12);p=np.fromiter((.5*(1+math.erf(float(v)/math.sqrt(2))) for v in x),float,len(x));d=np.divide(np.exp(-.5*x*x)/math.sqrt(2*math.pi),s,out=np.zeros_like(m),where=s>1e-12)
 p=np.where(s>1e-12,p,m>=0);return p*o,d*o

def overlap_score(p):
 a,b,c,d=np.asarray(p,float);u=a-b;v=c-d
 span=np.maximum(0.,np.minimum(np.maximum(a,b),np.maximum(c,d))-np.maximum(np.minimum(a,b),np.minimum(c,d)))
 return np.sign(u)*np.sign(v)*span

def gradient_probability(p,mask,mode='overlap'):
 p=np.asarray(p,float);mask=np.asarray(mask,bool)
 if p.ndim!=2 or p.shape[0]!=4 or mask.shape!=(p.shape[1],) or np.any((p<0)|(p>1)) or not np.isfinite(p).all():raise ValueError('probability panel ABI')
 if mode not in ('overlap','product'):raise ValueError('unknown distribution objective')
 def local(x):
  a,b,c,d=x;u=a-b;v=c-d
  return (overlap_score(x) if mode=='overlap' else u*v)+.0625*(abs(u)+abs(v))
 # Vectorized per-cell central derivative. Expected count drift is computed
 # separately over the real whole zone, not only witnessed cells.
 eps=1e-4;G=[];u=p[0]-p[1];v=p[2]-p[3];drift=(np.sign(u.mean()),-np.sign(u.mean()),np.sign(v.mean()),-np.sign(v.mean()))
 for i in range(4):
  a=p.copy();b=p.copy();a[i]=np.minimum(1.,a[i]+eps);b[i]=np.maximum(0.,b[i]-eps)
  g=np.divide(local(a)-local(b),a[i]-b[i],out=np.zeros(p.shape[1]),where=a[i]!=b[i])-.25*drift[i]
  G.append(g*mask)
 return np.stack(G)

def acquire_distribution(pairs,memories,mode='overlap'):
 if len(pairs)%2 or any(pairs[i]['phase']!=pairs[i+1]['phase'] for i in range(0,len(pairs),2)):raise ValueError('paired context provenance')
 out=[];reports=[]
 for z,mem in enumerate(memories):
  n=mem.stable.n;G=np.zeros((n,DIM));chem=[];stats=dict(groups=0,witness_cells=0,conflict=0,nonzero=0,mean_overlap=0.)
  for i in range(0,len(pairs),2):
   x,y=(p['zones'].get(z) for p in pairs[i:i+2]);
   if x is None or y is None:continue
   ta,_,_=observed(*x);tb,_,_=observed(*y);conf=ta*tb<0;mask=((ta!=0)|(tb!=0))&~conf;stats['conflict']+=int(conf.sum());stats['witness_cells']+=int(mask.sum())
   if not np.any(mask):continue
   ends=(*x,*y);probs,deriv=zip(*(probability(r['expected_margin'],r['expected_sd'],r['open']) for r in ends),strict=True);p=np.stack(probs);grad=gradient_probability(p,mask,mode);stats['groups']+=1;stats['mean_overlap']+=float(np.mean(overlap_score(p)))
   for r,g,d in zip(ends,grad,deriv,strict=True):
    scale=float(r['radius'])*math.sin(float(r['angle']));c=float(r['chemistry']);s=np.asarray(r['slope'],float);f=np.asarray(r['feature'],float)
    raw=g*d*s*scale*c;raw=np.clip(raw,-1.,1.);stats['nonzero']+=int(np.count_nonzero(abs(raw)>1e-10))
    if np.any(abs(raw)>1e-10):G+=np.outer(normal_residual(raw,r['basis']),f);chem.append(c)
  ready=float(np.mean(chem)) if chem else 0.;budget=metabolic_budget(ready)
  if budget['rank']:delta,info=truncated_delta(G,mem.witness.basis.T,ready,rank=min(2,budget['rank']),cap=.4)
  else:delta,info=Receiver.zero(n),dict(protected_rank=mem.witness.rank,update_norm=0.,delta_rank=0,protected_error=0.)
  if stats['groups']:stats['mean_overlap']/=stats['groups']
  out.append(delta);reports.append(dict(zone=z,readiness=ready,gradient_norm=float(np.linalg.norm(G)),mode=mode,**stats,**info))
 return out,reports

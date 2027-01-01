"""Detached sequential relation learning with an old observed contrast guard.
Actual contact projection and local row weights; no labels in proposals.
Correctness measured by frozen old evaluation centroids and held new probe.
"""
from pathlib import Path
import argparse,json,numpy as np,torch
from contrast_learning import fit_directions,data,ANGLE,ContactProjector
from limit import make

def labels(w,trainX,trainY,X):
 u=w/np.linalg.norm(w);v=X@u;f=trainX@u;mu=np.array([f[trainY==k].mean() for k in (0,1)]);return v,mu

def predict(v,mu):return np.argmin((v[:,None]-mu[None,:])**2,axis=1)

def protected(w,desired,p):
 p=p/np.linalg.norm(p);old=p*(p@w);free=w-old;r=np.linalg.norm(free);dose=np.linalg.norm(desired-w)
 if r<1e-10 or dose>2*r or len(w)<3:return w.copy(),False
 u=free/r;h=desired-w;h=h-p*(p@h)-u*(u@h);n=np.linalg.norm(h)
 if n<1e-10:return w.copy(),False
 angle=2*np.arcsin(dose/(2*r));return old+r*(np.cos(angle)*u+np.sin(angle)*h/n),True

def one(seed):
 tree,mask=make(seed);p=ContactProjector(mask,seed+7);rng=np.random.default_rng(seed+11);out=[]
 for b,ids in enumerate(p.indices):
  ids=np.array(ids,copy=True);base=np.linalg.qr(rng.normal(size=(64,5)))[0].T;old,new,nuisance=base[0],base[1],base[2:]
  of,oy,op=data(rng,p,b,old,nuisance,80);oh,ohy,ohp=data(rng,p,b,old,nuisance,80);nf,ny,npair=data(rng,p,b,new,nuisance,80);nh,nhy,nhp=data(rng,p,b,new,nuisance,80)
  of,oh,nf,nh=(x[:,ids].astype(np.float64) for x in (of,oh,nf,nh));w0=tree.w_syn[b,ids].numpy().astype(np.float64)
  def unordered(q):q=q.copy();flip=rng.random(len(q))<.5;q[flip]=q[flip,::-1];return q
  w=fit_directions(of,unordered(op),w0,seed+b)['structural'];v,omu=labels(w,of,oy,oh);old_correct=predict(v,omu)==ohy
  d=of[op[:,0]]-of[op[:,1]];_,sv,vt=np.linalg.svd(d,full_matrices=False);direction=vt[0];ws=fit_directions(nf,unordered(npair),w,seed+b+333);ws['protected'],ok=protected(w,ws['structural'],direction);rows={}
  for k,u in ws.items():
   ov=oh@(u/np.linalg.norm(u));o=predict(ov,omu)==ohy;nv,nmu=labels(u,nf,ny,nh);n=predict(nv,nmu)==nhy
   rows[k]=dict(old_correct=int(o.sum()),retained=int((o&old_correct).sum()),old_total=len(o),new_correct=int(n.sum()),new_total=len(n),delta=float(np.linalg.norm(u-w)),old_projection_change=float(abs(direction@(u-w))),norm=float(np.linalg.norm(u)))
  out.append(dict(seed=seed,branch=b,contacts=len(ids),pre_old_correct=int(old_correct.sum()),protected_feasible=ok,arms=rows))
 return out

def run(seeds):return dict(records=[r for seed in seeds for r in one(seed)],scope='synthetic local relation-pair contrast learning at actual contact mask; old probe centroids frozen, no Flat, no physical ticks; no inference targets used for row updates; one observed contrast subspace guard')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[16063,16067,16069,16073,16087,16091,16097,16103]);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.output.write_text(json.dumps(run(a.seeds),indent=2,allow_nan=False))

#!/usr/bin/env python3
import argparse,json,os,time
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
from hmce_h4 import rng,normalize,orth
SEEDS=(5101,5113,5129);DELTAS=(0.,.015,.04,.10,.25);NOISE=(.005,.02,.05);DIMS=(42,60,64);PAIRS=128

def world(seed,split,delta,sigma):
 g=rng(seed,split);u=normalize(g.normal(size=(PAIRS,64)).astype(np.float32));t=g.normal(size=(PAIRS,64)).astype(np.float32);t=normalize(t-(t*u).sum(1,keepdims=True)*u);z=np.stack([normalize(u-delta*t),normalize(u+delta*t)],axis=1).reshape(-1,64);gallery=normalize(z+sigma*g.normal(size=z.shape).astype(np.float32));q=normalize(z+sigma*g.normal(size=z.shape).astype(np.float32));return gallery,q

def measure(gal,q,p,dim):
 a=normalize(gal@p[:,:dim]);b=normalize(q@p[:,:dim]);sc=b@a.T;ix=sc.argmax(1);top=sc[np.arange(len(ix)),ix];second=np.partition(sc,-2,axis=1)[:,-2];margin=top-second;correct=ix==np.arange(len(ix));return margin,correct

def qualify(m,c):
 candidates=np.unique(np.r_[2e-6,m[m>2e-6],np.inf]);
 for t in candidates:
  acc=(m>=t)&(m>2e-6)
  if acc.sum()>=20 and np.all(c[acc]):return float(t)
 return None

def metrics(m,c,t):
 a=(m>=t)&(m>2e-6)if t is not None else np.zeros(len(m),bool);return {'n':len(m),'forced_correct':int(c.sum()),'accepted':int(a.sum()),'accepted_correct':int((a&c).sum()),'accepted_wrong':int((a&~c).sum()),'unaccepted_correct':int((~a&c).sum()),'median_margin':float(np.median(m))}

def run():
 results=[]
 for seed in SEEDS:
  p=orth(rng(seed,8),64)
  for d in DELTAS:
   for s in NOISE:
    ca,cq=world(seed,100,d,s);ga,q=world(seed,101,d,s)
    for dim in DIMS:
     m,c=measure(ca,cq,p,dim);th=qualify(m,c);tm,tc=measure(ga,q,p,dim);results.append({'seed':seed,'delta':d,'sigma':s,'dimensions':dim,'threshold':th,'cal':metrics(m,c,th),'test':metrics(tm,tc,th),'source_identity_authority':False,'true_latent_alias':d==0})
 return {'protocol':'HMCE-H5b-20261230-v1','rows':results,'release_permitted':False}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();start=time.perf_counter();r=run();r['wall_s']=time.perf_counter()-start
 with open(a.out,'x')as f:json.dump(r,f,sort_keys=True,indent=2,allow_nan=False)
 print(len(r['rows']), 'rows,',round(r['wall_s'],3),'seconds')

#!/usr/bin/env python3
"""HMCE-H5 256-byte record: observed typed A, declared B, immutable identity view."""
import argparse,json,math,os,time
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
from hmce_h4 import rng,normalize,orth,onehot,pack,unpack,lookup,base_data
SEEDS=(5003,5011,5039);SIZES=(128,1024,4096);K=64;TRAIN=1024;Q=256
DT=np.dtype([('identity','<f4',(42,)),('a','u1',(64,)),('a_known','u1',(8,)),('b','u1',(16,))],align=False);assert DT.itemsize==256
def record(identity,a,known,b):
 i=np.asarray(identity,dtype=np.float32);a=np.asarray(a,dtype=np.float32);known=np.asarray(known);b=np.asarray(b)
 if i.shape!=(len(a),42)or a.shape!=(len(i),64)or known.shape!=a.shape or known.dtype!=np.bool_ or b.shape!=a.shape or not np.isfinite(i).all() or not np.isfinite(a[known]).all() or np.any((a[known]<0)|(a[known]>1)):raise ValueError('incompatible bounded observed fields')
 z=np.zeros(len(i),dtype=DT);z['identity']=i;z['a']=np.rint(np.where(known,a,0)*255).astype(np.uint8);z['a_known']=np.packbits(known,axis=1,bitorder='little');z['b']=pack(b);return z
def read(r):
 if r.dtype!=DT:raise ValueError('invalid record layout')
 mask=np.unpackbits(r['a_known'],axis=1,bitorder='little').astype(bool)
 values=r['a'].astype(np.float32)/255.;values[~mask]=np.nan
 return values,mask,unpack(r['b'])
def fit_matrix(x,y):
 x=np.column_stack([x,np.ones(len(x),dtype=np.float32)]).astype(np.float64);return np.linalg.solve(x.T@x+.1*np.eye(x.shape[1]),x.T@y.astype(np.float64)).astype(np.float32)
def linear(x,w):return np.column_stack([x,np.ones(len(x),dtype=np.float32)])@w
def data(seed,stream,n):
 g=rng(seed,stream);z,b=base_data(seed,stream+10000,n);a=np.repeat(g.random((n//2,64),dtype=np.float32),2,0);known=np.repeat(g.random((n//2,64))>.22,2,0);return z,a,known,b
def dense_input(z,a,known,b):return np.concatenate([z,np.where(known,a,0).astype(np.float32)/8,known.astype(np.float32)/8,onehot(b)/8],axis=1)
class Models:
 def __init__(self,seed):
  g=rng(seed,8);self.P=orth(g,64);z,a,k,b=data(seed,9,TRAIN);x=normalize(z+g.normal(size=z.shape).astype(np.float32)*.02);raw=dense_input(x,a,k,b);self.mean=raw.mean(0).astype(np.float32);_,_,v=np.linalg.svd((raw-self.mean).astype(np.float64),full_matrices=False);self.PCA=v[:64].T.astype(np.float32);f=(raw-self.mean)@self.PCA;self.decoder=fit_matrix(f,np.concatenate([np.where(k,a,0),k.astype(np.float32),onehot(b)],axis=1));
 def encode(self,mode,z,a,k,b):
  if mode=='typed_hybrid':return record(normalize(z@self.P[:,:42]),a,k,b)
  if mode=='typed_b_only':return normalize(z@self.P[:,:60]),pack(b)
  return ((dense_input(z,a,k,b)-self.mean)@self.PCA).astype(np.float32)
 def anchor(self,mode,e):return e['identity']if mode=='typed_hybrid'else e[0]if mode=='typed_b_only'else e
 def observed(self,mode,e):
  if mode=='typed_hybrid':return read(e)
  if mode=='typed_b_only':return np.full((len(e[0]),64),np.nan,np.float32),np.zeros((len(e[0]),64),bool),unpack(e[1])
  x=linear(e,self.decoder);k=x[:,64:128]>=.5;a=np.clip(x[:,:64],0,1);a[~k]=np.nan;b=x[:,128:].reshape(-1,64,4).argmax(2).astype(np.uint8);return a,k,b
 def bytes(self,mode,e):
  if mode=='typed_hybrid':return e.dtype.itemsize
  if mode=='typed_b_only':return e[0][0].nbytes+e[1][0].nbytes
  return e[0].nbytes
 def para(self,mode):return 64*42*4 if mode=='typed_hybrid'else 64*60*4 if mode=='typed_b_only'else self.PCA.nbytes+self.mean.nbytes+self.decoder.nbytes
def eval_world(seed,n,alias=False):
 m=Models(seed);z,a,k,b=data(seed,100+n,n);g=rng(seed,200+n);x=normalize(z+.02*g.normal(size=z.shape).astype(np.float32));q=normalize(z+.02*g.normal(size=z.shape).astype(np.float32));
 if alias:
  z[1::2]=z[::2];x=z.copy();q=z.copy()
 ix=g.permutation(n)[:min(Q,n)];qa=a[ix].copy();qk=k[ix].copy();qb=b[ix].copy();mask=g.random(qa.shape)<.35;qa[mask]=g.random(np.count_nonzero(mask),dtype=np.float32);flip=g.random(qk.shape)<.12;qk ^=flip;j=g.integers(0,64,size=(len(ix),16));qb[np.arange(len(ix))[:,None],j]=(qb[np.arange(len(ix))[:,None],j]+1)%4;out={}
 for mode in ('typed_hybrid','typed_b_only','dense64'):
  ga=m.encode(mode,x,a,k,b);old=m.encode(mode,q[ix],a[ix],k[ix],b[ix]);new=m.encode(mode,q[ix],qa,qk,qb);assert m.bytes(mode,ga)==m.bytes(mode,new)==256
  ap,pk,bp=m.observed(mode,new);valid=qk&pk;err=np.abs(qa[valid]-ap[valid]);false=int((pk&~qk).sum());absent=int((~pk&qk).sum());
  out[mode]={'record_bytes':256,'shared_model_bytes':m.para(mode),'identity':lookup(m.anchor(mode,ga),m.anchor(mode,old),ix),'changed_properties':lookup(m.anchor(mode,ga),m.anchor(mode,new),ix),'exact_anchor_revision':bool(np.array_equal(m.anchor(mode,old),m.anchor(mode,new))),'A_mask_exact':int(np.sum((qk==pk).all(1))),'A_missing_false_observed':false,'A_observed_refused':absent,'A_observed_count':int(qk.sum()),'A_scored':len(err),'A_rmse':float(np.sqrt(np.mean(err.astype(np.float64)**2)))if len(err)else None,'A_max_abs_error':float(err.max())if len(err)else None,'B_cell_accuracy':float((bp==qb).mean()),'B_full_exact':int(np.sum((bp==qb).all(1)))}
  if mode=='typed_hybrid':assert false==absent==0 and out[mode]['A_max_abs_error']<=1/510+1e-7 and out[mode]['B_full_exact']==len(ix) and out[mode]['exact_anchor_revision']
 if alias:assert all(r['identity']['unique_correct']==0 and r['identity']['tied']==r['identity']['n']for r in out.values())
 return dict(seed=seed,n=n,alias=alias,query_count=len(ix),models=out)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();start=time.perf_counter();r={'protocol':'HMCE-H5-20261230-v1','source':'authored typed storage and retrieval signals; not native semantic learning','record_bytes':DT.itemsize,'field_sizes':{'identity':168,'A':64,'A_present':8,'B':16},'rows':[],'release_permitted':False}
 for s in SEEDS:
  for n in SIZES:
   x=eval_world(s,n);r['rows'].append(x);z=x['models']['typed_hybrid'];print(s,n,z['changed_properties']['unique_correct'],z['A_max_abs_error'],z['B_full_exact'],flush=True)
  r['rows'].append(eval_world(s,128,alias=True))
 r['wall_s']=time.perf_counter()-start
 with open(a.out,'x')as f:json.dump(r,f,sort_keys=True,indent=2,allow_nan=False)
if __name__=='__main__':main()

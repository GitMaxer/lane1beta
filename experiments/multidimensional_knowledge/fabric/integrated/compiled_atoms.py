"""Exact epoch-bound per-coordinate contributions from streaming row basis."""
import numpy as np
from dataclasses import dataclass

class CompiledAtoms:
 def __init__(self,basis,vx,vy):
  self.basis=basis;self.epoch=basis.epoch;self.a=basis.schema.a;self.p=basis.p
  if self.a*(self.p-1)>32767:raise ValueError("int16 accumulation bound")
  self.ids=dict(basis.schema.ids)
  valid=basis.qualify(vx,vy);d=len(self.ids)
  R=np.eye(d,dtype=np.int64);R[basis.piv]-=basis.R;R%=self.p
  B=np.zeros((d,int(valid.sum())),np.int64);B[basis.piv]=basis.B[:,valid]
  self.res=R.astype(np.int8);self.values=B.astype(np.int8);self.inverse=basis.inv[valid].astype(np.int8)
  for a in (self.res,self.values,self.inverse):a.flags.writeable=False
  # Exact signatures per atom. Same class if all residue and all RHS bytes
  # are equal; dictionary key equality is exact (hash collision not authority).
  keys={};equiv=[]
  for i in range(d):
   key=(self.res[i].tobytes(), self.values[i].tobytes())
   if key not in keys:keys[key]=len(keys)
   equiv.append(keys[key])
  self.equiv=np.asarray(equiv,dtype=np.int32);self.equiv.flags.writeable=False
 @property
 def current(self):return self.basis.epoch==self.epoch
 @property
 def bytes(self):return self.res.nbytes+self.values.nbytes+self.inverse.nbytes+self.equiv.nbytes
 def point(self,xx,chunk=2048):
  n=len(xx);out=np.full(n,-1,dtype=np.int16)
  if not self.current or not len(self.inverse):return out
  # Unknown/new atom is explicit refusal, not coercion or guessed coordinate.
  for i in range(0,n,chunk):
   batch=xx[i:i+chunk];ids=np.array([[self.ids.get((a,int(v)),-1) for a,v in enumerate(x)] if len(x)==self.a else [-1]*self.a for x in batch],dtype=np.int32)
   known=np.all(ids>=0,axis=1);safe=np.maximum(ids,0)
   residual=self.res[safe].sum(1,dtype=np.int16)%self.p
   vals=self.values[safe].sum(1,dtype=np.int16)%self.p
   y=self.inverse[np.arange(len(self.inverse))[None,:],vals]
   keep=known&(residual==0).all(1)&(y==y[:,0,None]).all(1)
   out[i:i+len(batch)]=np.where(keep,y[:,0],-1)
  return out
 def partial(self,sets):
  if not self.current or not len(self.inverse) or len(sets)!=self.a:return -1
  base=[]
  for a,s in enumerate(sets):
   if not s:return -1
   ids=[self.ids.get((a,int(v)),-1)for v in s]
   if any(i<0 for i in ids)or any(self.equiv[i]!=self.equiv[ids[0]]for i in ids):return -1
   base.append(ids[0])
  if np.any(self.res[base].sum(0,dtype=np.int16)%self.p):return -1
  z=self.values[base].sum(0,dtype=np.int16)%self.p;y=self.inverse[np.arange(len(self.inverse)),z]
  return int(y[0]) if np.all(y==y[0])else -1

"""Context-conditioned component binding before optional null-space carving."""
import numpy as np
from osc_recognition import CarvedTensor,OrderedMAP,rng,normalize,require
class RotatedCarvedTensor(CarvedTensor):
 def __init__(self,seed,d,p,vocab,carve):
  super().__init__(seed,d,p,vocab,True);require(type(carve)is bool,'carve control');self.carve=carve
 def transform(self,path):
  require(type(path)is tuple and 0<len(path)<self.d and all(type(x)is int for x in path),'bounded ordered context');a=[];b=[]
  for i in range(self.p):
   r=rng(self.seed,'ordered-context-component',[path,i]);a.append(r.permutation(self.d));b.append(r.integers(0,2,self.d,dtype=np.int8)*2-1)
  return np.stack(a),np.stack(b)
 def factors(self,path):
  p,s=self.transform(path);x=np.take_along_axis(self.fillers,p[None,:,:],axis=-1)*s[None,:,:]
  if self.carve:
   u=self.basis(path);z=x.astype(np.float64);return normalize(z-(z@u)@u.T).astype(np.float32)
  return x
class CompactMAP(OrderedMAP):
 def __init__(self,seed,d,vocab,compact):
  require(type(compact)is bool,'compact book');self.seed=seed;self.d=d;self.vocab=vocab;self.compact=compact;self.scale=np.float32(1/np.sqrt(d));a=np.stack([self.atom('filler',i)for i in range(vocab)]);self.fillers=a if compact else a.astype(np.float32)*self.scale;self.trace=np.zeros(d,dtype=np.float32)
 def binding(self,path,j):
  v=self.fillers[j]*self.mask(path);return v.astype(np.float32)*self.scale if self.compact else v
 def scores(self,path):
  q=self.trace*self.mask(path)
  if self.compact:return (self.fillers.astype(np.float32)*self.scale)@q
  return self.fillers@q

"""Integer tensor-symbolic codebook; exact source-checked lifecycle."""
from dataclasses import dataclass
import numpy as np
import hashlib,json
from osc_recognition import rng,require

def commitment(path,rev,p):return hashlib.sha256(json.dumps([path,rev,p],separators=(',',':')).encode()).hexdigest()
@dataclass(frozen=True,slots=True)
class Entry:
 revision:int
 digest:str
class FactorizedBipolar:
 def __init__(self,seed,shape,vocab):
  require(type(seed)is int and type(shape)is tuple and 1<=len(shape)<=3 and all(type(d)is int and d>0 and d%8==0 for d in shape)and 0<vocab<=65536,'fixed bipolar geometry');self.seed=seed;self.shape=shape;self.vocab=vocab;self.D=int(np.prod(shape));self.books=[]
  require(self.D<=65536,'bounded trace')
  for i,d in enumerate(shape):
   x=np.stack([rng(seed,'factorized-bipolar-item',[i,j]).integers(0,2,d,dtype=np.uint8)for j in range(vocab)]);self.books.append(np.packbits(x,axis=1,bitorder='little'))
  self.trace=np.zeros(shape,dtype=np.int16);self.directory={};self.tombstones={}
 def components(self,path,ids=None):
  require(type(path)is tuple and path and all(type(x)is int for x in path),'ordered source path');out=[]
  for i,d in enumerate(self.shape):
   r=rng(self.seed,'factorized-bipolar-path',[path,i]);p=r.permutation(d);sgn=r.integers(0,2,d,dtype=np.int8)*2-1;book=self.books[i] if ids is None else self.books[i][ids];v=np.unpackbits(book,axis=-1,count=d,bitorder='little').astype(np.int8)*2-1;out.append(v[...,p]*sgn)
  return out
 def binding(self,path,j):
  require(type(j)is int and 0<=j<self.vocab,'candidate');f=self.components(path,j);x=f[0]
  for v in f[1:]:x=np.multiply.outer(x,v)
  return x
 def _candidate(self,delta):
  z=self.trace.astype(np.int32)+delta.astype(np.int32);require(np.max(z)<=32767 and np.min(z)>=-32768,'int16 overflow');return z.astype(np.int16)
 def insert(self,path,rev,j):
  require(type(path)is tuple and path not in self.directory and type(rev)is int and rev>=0 and rev>self.tombstones.get(path,-1),'new current revision');z=self._candidate(self.binding(path,j));self.trace=z;self.directory[path]=Entry(rev,commitment(path,rev,j))
 def _current(self,path,rev,j):
  e=self.directory.get(path);require(e is not None and type(rev)is int and e.revision==rev and type(j)is int and 0<=j<self.vocab and e.digest==commitment(path,rev,j),'current source proof');return e
 def replace(self,path,rev,j,new_rev,new_j):
  self._current(path,rev,j);require(type(new_rev)is int and new_rev>rev,'new revision');z=self._candidate(self.binding(path,new_j).astype(np.int16)-self.binding(path,j));self.trace=z;self.directory[path]=Entry(new_rev,commitment(path,new_rev,new_j))
 def retract(self,path,rev,j,tomb):
  self._current(path,rev,j);require(type(tomb)is int and tomb>rev,'monotone tombstone');z=self._candidate(-self.binding(path,j));self.trace=z;del self.directory[path];self.tombstones[path]=tomb
 def scores(self,path):
  f=[v.astype(np.int32)for v in self.components(path)];t=self.trace.astype(np.int32);require(self.D*int(np.max(np.abs(t)))<2**31,'safe int32 contraction')
  if len(f)==1:return f[0]@t
  if len(f)==2:return np.sum((f[0]@t)*f[1],axis=1,dtype=np.int32)
  # Factor i contractions preserve exact integer result; intermediate m×d1×d2.
  a=f[0]@t.reshape(self.shape[0],-1);a=a.reshape(-1,self.shape[1],self.shape[2]);return np.einsum('vjk,vj,vk->v',a,f[1],f[2],dtype=np.int32,optimize=True)
 def verified(self,path,rev):
  e=self.directory.get(path)
  if e is None or type(rev)is not int or e.revision!=rev:return None
  p=int(self.scores(path).argmax());return p if e.digest==commitment(path,rev,p)else None
 @property
 def book_bytes(self):return sum(x.nbytes for x in self.books)

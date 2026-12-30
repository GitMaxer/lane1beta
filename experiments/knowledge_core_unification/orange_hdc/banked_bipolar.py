"""Independent exact packed tensor banks under a shared revision authority."""
import numpy as np
from factorized_bipolar import FactorizedBipolar,Entry,commitment
from osc_recognition import rng,require
class FastBank(FactorizedBipolar):
 def __init__(self,seed,shape,vocab):
  require(type(seed)is int and type(shape)is tuple and 1<=len(shape)<=3 and all(type(d)is int and d>0 and d%8==0 for d in shape)and type(vocab)is int and 0<vocab<=65536,'fixed bank geometry');self.seed=seed;self.shape=shape;self.vocab=vocab;self.D=int(np.prod(shape));require(self.D<=65536,'bounded trace');self.books=[rng(seed,'bank-packed-bipolar-item',[i,d]).integers(0,256,(vocab,d//8),dtype=np.uint8)for i,d in enumerate(shape)];self.trace=np.zeros(shape,dtype=np.int16);self.directory={};self.tombstones={}
class BankedBipolar:
 def __init__(self,seed,shapes,vocab):
  require(type(shapes)is tuple and 0<len(shapes)<=8 and sum(int(np.prod(sh))for sh in shapes)==4096,'equal counter dimension');self.seed=seed;self.shapes=shapes;self.D=4096;self.vocab=vocab;self.banks=[FastBank(seed*1009+i,sh,vocab)for i,sh in enumerate(shapes)];self.directory={};self.tombstones={}
 def _apply(self,z):
  require(len(z)==len(self.banks),'atomic complete bank set')
  for b,t in zip(self.banks,z):b.trace=t
 def insert(self,path,rev,j):
  require(type(path)is tuple and path not in self.directory and type(rev)is int and rev>=0 and rev>self.tombstones.get(path,-1),'current source');z=[b._candidate(b.binding(path,j))for b in self.banks];self._apply(z);self.directory[path]=Entry(rev,commitment(path,rev,j))
 def current(self,path,rev,j):
  e=self.directory.get(path);require(e is not None and type(rev)is int and e.revision==rev and type(j)is int and 0<=j<self.vocab and e.digest==commitment(path,rev,j),'current source proof')
 def replace(self,path,rev,j,new_rev,new_j):
  self.current(path,rev,j);require(type(new_rev)is int and new_rev>rev,'new revision');z=[b._candidate(b.binding(path,new_j).astype(np.int16)-b.binding(path,j))for b in self.banks];self._apply(z);self.directory[path]=Entry(new_rev,commitment(path,new_rev,new_j))
 def retract(self,path,rev,j,tomb):
  self.current(path,rev,j);require(type(tomb)is int and tomb>rev,'new tombstone');z=[b._candidate(-b.binding(path,j))for b in self.banks];self._apply(z);del self.directory[path];self.tombstones[path]=tomb
 def scores(self,path):
  z=sum(b.scores(path).astype(np.int64)for b in self.banks);require(np.max(np.abs(z))<2**31,'safe score sum');return z.astype(np.int32)
 def verified(self,path,rev):
  e=self.directory.get(path)
  if e is None or type(rev)is not int or e.revision!=rev:return None
  p=int(self.scores(path).argmax());return p if e.digest==commitment(path,rev,p)else None
 @property
 def book_bytes(self):return sum(b.book_bytes for b in self.banks)
 @property
 def trace_bytes(self):return sum(b.trace.nbytes for b in self.banks)

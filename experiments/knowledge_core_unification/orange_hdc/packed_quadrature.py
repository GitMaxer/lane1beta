"""Q4 two-bit Gray phase atoms, signed accumulators and exact packed dot."""
from __future__ import annotations
import numpy as np

U=np.array([1,1,-1,-1],dtype=np.int16);V=np.array([1,-1,-1,1],dtype=np.int16)

def check_phase(x):
 if not isinstance(x,np.ndarray)or x.dtype.kind not in 'ui' or np.any(x<0)or np.any(x>3):raise ValueError('Q4 phase')
 return x

def bind(a,b):return (check_phase(a).astype(np.int32)+check_phase(b).astype(np.int32))&3
def unbind(a,b):return (check_phase(a).astype(np.int32)-check_phase(b).astype(np.int32))&3

def pack(x):
 x=np.asarray(x,dtype=np.uint8);d=x.shape[-1];n=((d+63)//64)*64
 if n!=d:x=np.pad(x,[(0,0)]*(x.ndim-1)+[(0,n-d)])
 return np.ascontiguousarray(np.packbits(x,axis=-1,bitorder='little')).view(np.uint64)

def accum(keys,values):
 x=bind(keys,values)
 if x.ndim!=2 or len(x)>32767:raise ValueError('signed accumulator bounds')
 return U[x].sum(0,dtype=np.int16),V[x].sum(0,dtype=np.int16)

def decode(u,v,key):
 k=check_phase(key);u=np.asarray(u,dtype=np.int32);v=np.asarray(v,dtype=np.int32)
 if u.shape!=v.shape or u.shape!=k.shape:raise ValueError('bundle/key shape')
 return np.choose(k,(u,-v,-u,v)),np.choose(k,(v,u,-v,-u))

def bitplane_dot(positive,x):
 """x signed integer vector, positive packed bipolar-code signs. Exact int64."""
 x=np.asarray(x)
 if x.ndim!=1 or x.dtype.kind!='i' or x.size==0 or positive.ndim!=2 or positive.shape[-1]!=(len(x)+63)//64 or np.any(np.abs(x.astype(np.int64))>32768):raise ValueError('packed dot shape/range')
 x=x.astype(np.int32);bits=int(np.abs(x).max()).bit_length()+1
 out=np.zeros(len(positive),dtype=np.int64)
 for i in range(bits):
  p=((x>>i)&1).astype(np.uint8)
  if not p.any():continue
  pp=pack(p);both=np.bitwise_count(positive&pp).sum(axis=1,dtype=np.int64);count=int(p.sum());weight=-(1<<i)if i==bits-1 else 1<<i
  out+=weight*(2*both-count)
 return out

class PackedQ4:
 def __init__(self,book):
  check_phase(book)
  if book.ndim!=2 or min(book.shape)<=0:raise ValueError('codebook shape')
  self.dim=book.shape[1];self.u=pack(U[book]>0);self.v=pack(V[book]>0)
 def score(self,u,v,key):
  a,b=decode(u,v,key)
  if len(a)!=self.dim:raise ValueError('wrong dimension')
  s=bitplane_dot(self.u,a)+bitplane_dot(self.v,b)
  if np.any(s%2):raise ArithmeticError('Q4 integer parity')
  return s//2
 @property
 def nbytes(self):return self.u.nbytes+self.v.nbytes

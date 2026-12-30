"""Exact bounded masked Walsh pointer codebook and full-vocabulary integer cleanup."""
import ctypes,hashlib
from pathlib import Path
import numpy as np
from osc_recognition import require,rng

def fwht(x):
 a=np.asarray(x);require(a.dtype==np.int32 and a.ndim>=1 and 0<a.shape[-1]<=16384 and a.shape[-1]&(a.shape[-1]-1)==0,'bounded int32 power-of-two transform');n=a.shape[-1];require(int(np.max(np.abs(a.astype(np.int64))))*n<2**31,'safe transform dynamic range');r=np.ascontiguousarray(a).copy();h=1
 while h<n:
  z=r.reshape(*r.shape[:-1],-1,2,h);u=z[...,0,:].copy();v=z[...,1,:].copy();z[...,0,:]=u+v;z[...,1,:]=u-v;h*=2
 return r
class WalshBook:
 def __init__(self,seed,d,vocab):
  require(type(seed)is int and type(d)is int and 8<=d<=16384 and d&(d-1)==0 and type(vocab)is int and 1<vocab<=65536,'fixed bounded codebook');self.seed=seed;self.d=d;self.vocab=vocab;self.blocks=(vocab+d-1)//d;self.masks=rng(seed,'masked-walsh-pointer-v1',[d,vocab]).integers(0,256,(self.blocks,d//8),dtype=np.uint8)
 def sign(self):return np.unpackbits(self.masks,axis=1,bitorder='little',count=self.d).astype(np.int32)*2-1
 def rows(self,ids):
  ids=np.asarray(ids,dtype=np.int64);require(ids.ndim==1 and np.all((0<=ids)&(ids<self.vocab)),'valid pointer ids');r=ids%self.d;a=np.bitwise_and(r[:,None],np.arange(self.d)[None,:]);p=np.zeros(a.shape,dtype=np.int8)
  while np.any(a):p^=(a&1).astype(np.int8);a>>=1
  return (self.sign()[ids//self.d]*(1-2*p)).astype(np.int8)
 def packed(self):
  out=np.empty((self.vocab,self.d//8),dtype=np.uint8)
  for i in range(0,self.vocab,256):out[i:i+256]=np.packbits(self.rows(np.arange(i,min(i+256,self.vocab)))>0,axis=1,bitorder='little')
  return out
 def scores(self,t):
  t=np.asarray(t);require(t.shape==(self.d,)and t.dtype in(np.int16,np.int32)and int(np.max(np.abs(t.astype(np.int64))))<=32768,'bounded query vector');return fwht(self.sign()*t.astype(np.int32)) .ravel()[:self.vocab].copy()
 @property
 def book_bytes(self):return self.masks.nbytes
 def cross_geometry(self):
  masks=self.sign();maxabs=0;duplicate=antipodal=0;tails=[]
  for i in range(self.blocks):
   for j in range(i):
    z=fwht((masks[i]*masks[j]).astype(np.int32));maxabs=max(maxabs,int(np.max(abs(z))));duplicate+=int((z==self.d).sum());antipodal+=int((z==-self.d).sum());tails.append(int((abs(z)>.1*self.d).sum()))
  return dict(max_abs_cross_spectrum=maxabs,duplicate_cross_coefficients=duplicate,antipodal_cross_coefficients=antipodal,cross_coefficients_above_point1=sum(tails),spectra_count=len(tails))
class FastWalsh:
 def __init__(self,path):
  self.lib=ctypes.CDLL(str(Path(path)));self.f=self.lib.walsh_scores;self.f.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p];self.f.restype=ctypes.c_int
 def scores(self,b,t):
  require(type(b)is WalshBook and b.masks.dtype==np.uint8 and b.masks.flags.c_contiguous and b.masks.shape==(b.blocks,b.d//8),'canonical masks');t=np.asarray(t);require(t.dtype in(np.int16,np.int32)and t.shape==(b.d,)and int(np.max(np.abs(t.astype(np.int64))))<=32768,'bounded integer vector');t=np.ascontiguousarray(t,dtype=np.int32);out=np.empty(b.vocab,dtype=np.int32);require(self.f(t.ctypes.data,b.masks.ctypes.data,b.d,b.vocab,out.ctypes.data)==0,'bounded kernel');return out

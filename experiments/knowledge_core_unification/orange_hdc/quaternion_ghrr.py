"""Continuous SU(2) quaternion binding, finite-precision synthetic reference."""
import numpy as np
from osc_recognition import rng,require
from monomial_ghrr import proof

def mul(a,b):
 aw,ax,ay,az=np.moveaxis(a,-1,0);bw,bx,by,bz=np.moveaxis(b,-1,0)
 return np.stack((aw*bw-ax*bx-ay*by-az*bz,aw*bx+ax*bw+ay*bz-az*by,aw*by-ax*bz+ay*bw+az*bx,aw*bz+ax*by-ay*bx+az*bw),axis=-1)
def conj(a):return a*np.asarray((1,-1,-1,-1),dtype=a.dtype)
def norm(a):return a/np.linalg.norm(a,axis=-1,keepdims=True)
class QuaternionMemory:
 def __init__(self,seed,vocab,quantized=False):
  self.seed=seed;self.vocab=vocab;self.quantized=quantized;self.D=1024;self.trace=np.zeros((self.D,4),dtype=np.float32);self.identity=np.zeros_like(self.trace);self.identity[:,0]=1;self.book=np.stack([self.atom('quaternion-pointer',i)for i in range(vocab)]);self.cache={}
 def atom(self,domain,k):
  z=norm(rng(self.seed,domain,k).standard_normal((self.D,4)).astype(np.float32));return np.round(z*127).astype(np.int8)if self.quantized else z
 def real(self,z):return norm(z.astype(np.float32))if self.quantized else z
 def unit(self,k):
  if k not in self.cache:self.cache[k]=self.atom('quaternion-symbol',k)
  return self.real(self.cache[k])
 def key(self,seq):
  a=self.identity.copy()
  for i,t in enumerate(seq):
   a=mul(a,self.unit(t));
   if i%16==15:a=norm(a)
  return a
 def write(self,seq,v):self.trace+=mul(self.key(seq),self.real(self.book[v]))
 def scores(self,seq):return self.real(self.book).reshape(self.vocab,-1)@mul(conj(self.key(seq)),self.trace).reshape(-1)
 @property
 def book_bytes(self):return self.book.nbytes
 @property
 def cache_bytes(self):return sum(x.nbytes for x in self.cache.values())
class FHRRMemory:
 def __init__(self,seed,vocab):self.seed=seed;self.vocab=vocab;self.D=2048;self.trace=np.zeros(self.D,dtype=np.complex64);self.book=np.stack([self.atom('fhrr-pointer',i)for i in range(vocab)]);self.cache={}
 def atom(self,dom,k):return np.exp(1j*rng(self.seed,dom,k).uniform(-np.pi,np.pi,self.D)).astype(np.complex64)
 def unit(self,k):
  if k not in self.cache:self.cache[k]=self.atom('fhrr-symbol',k)
  return self.cache[k]
 def key(self,seq):
  z=np.ones(self.D,dtype=np.complex64)
  for i,t in enumerate(seq):z*=np.roll(self.unit(t),i)
  return z
 def write(self,seq,v):self.trace+=self.key(seq)*self.book[v]
 def scores(self,seq):return np.real(self.book.conj()@(self.trace*self.key(seq).conj()))
 @property
 def book_bytes(self):return self.book.nbytes
 @property
 def cache_bytes(self):return sum(x.nbytes for x in self.cache.values())
class MapByteMemory:
 def __init__(self,seed,vocab,d,dtype):self.seed=seed;self.vocab=vocab;self.D=d;self.trace=np.zeros(d,dtype=dtype);self.book=np.stack([rng(seed,'map-pointer',i).integers(0,256,d//8,dtype=np.uint8)for i in range(vocab)]);self.cache={}
 def unit(self,k):
  if k not in self.cache:self.cache[k]=rng(self.seed,'map-symbol',k).integers(0,2,self.D,dtype=np.int8)*2-1
  return self.cache[k]
 def key(self,seq):
  z=np.ones(self.D,dtype=np.int8)
  for i,t in enumerate(seq):z*=np.roll(self.unit(t),i)
  return z
 def write(self,seq,v):
  b=np.unpackbits(self.book[v],bitorder='little').astype(np.int8)*2-1;self.trace+=self.key(seq)*b
 def scores(self,seq):return (np.unpackbits(self.book,axis=1,bitorder='little').astype(np.float32)*2-1)@(self.trace.astype(np.float32)*self.key(seq))
 @property
 def book_bytes(self):return self.book.nbytes
 @property
 def cache_bytes(self):return sum(x.nbytes for x in self.cache.values())

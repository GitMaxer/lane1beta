"""Finite signed permutation matrix group, exact ordered binding and inverse."""
from dataclasses import dataclass
import numpy as np
import hashlib,json
from osc_recognition import rng,require
@dataclass(frozen=True,slots=True)
class Monomial:
 p:np.ndarray
 s:np.ndarray
 def validate(self):
  require(self.p.ndim==2 and self.s.shape==self.p.shape and np.all(np.sort(self.p,axis=1)==np.arange(self.p.shape[1]))and np.all((self.s==1)|(self.s==-1)),'signed permutation blocks')
  return self
 def mul(self,b):
  require(self.p.shape==b.p.shape,'same block geometry');return Monomial(np.take_along_axis(b.p,self.p,axis=1),self.s*np.take_along_axis(b.s,self.p,axis=1))
 def inv(self):
  q=np.argsort(self.p,axis=1).astype(self.p.dtype);return Monomial(q,np.take_along_axis(self.s,q,axis=1))
 def dense(self):
  g,m=self.p.shape;a=np.zeros((g,m,m),dtype=np.int8);a[np.arange(g)[:,None],np.arange(m)[None,:],self.p]=self.s;return a
 def left(self,dense):
  require(dense.shape==(self.p.shape[0],self.p.shape[1],self.p.shape[1]),'exact matrix trace');return np.take_along_axis(dense,self.p[:,:,None],axis=1)*self.s[:,:,None]

def same(a,b):return np.array_equal(a.p,b.p)and np.array_equal(a.s,b.s)

def runs(seq):
 out=[]
 for x in seq:
  if out and out[-1][0]==x:out[-1]=(x,out[-1][1]+1)
  else:out.append((x,1))
 return tuple(out)
class MatrixMemory:
 def __init__(self,seed,m,vocab,run_length=False):
  require(type(seed)is int and m in(4,8)and type(vocab)is int and 0<vocab<=4096 and type(run_length)is bool,'bounded matrix code');self.seed=seed;self.m=m;self.g=4096//(m*m);self.vocab=vocab;self.run_length=run_length;self.trace=np.zeros((self.g,m,m),dtype=np.int16);self.identity=Monomial(np.tile(np.arange(m,dtype=np.uint8),(self.g,1)),np.ones((self.g,m),dtype=np.int8));self.book_p=[];self.book_s=[]
  for i in range(vocab):a=self.atom('pointer',i);self.book_p.append(a.p);self.book_s.append(a.s)
  self.book_p=np.stack(self.book_p);self.book_s=np.stack(self.book_s);self.cache={}
 def atom(self,domain,k):
  r=rng(self.seed,domain,k);p=np.argsort(r.random((self.g,self.m)),axis=1).astype(np.uint8);s=r.integers(0,2,(self.g,self.m),dtype=np.int8)*2-1;return Monomial(p,s)
 def unit(self,k):
  # Purely derived key symbol cache; report separately from pointer book.
  a=self.cache.get(k)
  if a is None:a=self.atom('ordered-run'if self.run_length else'symbol',k);self.cache[k]=a
  return a
 def key(self,seq):
  require(type(seq)is tuple and all(type(x)is int for x in seq),'ordered source sequence');a=self.identity
  for x in runs(seq) if self.run_length else seq:a=a.mul(self.unit(x))
  return a
 def binding(self,seq,value):return self.key(seq).mul(Monomial(self.book_p[value],self.book_s[value])).dense()
 def write(self,seq,value):
  z=self.trace.astype(np.int32)+self.binding(seq,value);require(np.max(z)<=32767 and np.min(z)>=-32768,'exact counter overflow');self.trace=z.astype(np.int16)
 def scores(self,seq):
  t=self.key(seq).inv().left(self.trace.astype(np.int32));g=np.arange(self.g)[None,:,None];m=np.arange(self.m)[None,None,:];return np.sum(t[g,m,self.book_p]*self.book_s,axis=(1,2),dtype=np.int32)
 @property
 def book_bytes(self):return self.book_p.nbytes+self.book_s.nbytes
 @property
 def cache_bytes(self):return sum(x.p.nbytes+x.s.nbytes for x in self.cache.values())
class MapMemory:
 def __init__(self,seed,vocab,ordered):
  self.seed=seed;self.vocab=vocab;self.ordered=ordered;self.D=4096;self.book=np.stack([rng(seed,'map-pointer',i).integers(0,256,512,dtype=np.uint8)for i in range(vocab)]);self.trace=np.zeros(self.D,dtype=np.int16);self.cache={}
 def unit(self,x):
  if x not in self.cache:self.cache[x]=rng(self.seed,'map-symbol',x).integers(0,2,self.D,dtype=np.int8)*2-1
  return self.cache[x]
 def key(self,seq):
  z=np.ones(self.D,dtype=np.int8)
  for i,x in enumerate(seq):z*=np.roll(self.unit(x),i)if self.ordered else self.unit(x)
  return z
 def write(self,seq,value):
  b=np.unpackbits(self.book[value],bitorder='little').astype(np.int8)*2-1;z=self.trace.astype(np.int32)+self.key(seq)*b;require(np.max(z)<=32767 and np.min(z)>=-32768,'exact overflow');self.trace=z.astype(np.int16)
 def scores(self,seq):return (np.unpackbits(self.book,axis=1,bitorder='little').astype(np.int32)*2-1)@(self.trace.astype(np.int32)*self.key(seq))
 @property
 def book_bytes(self):return self.book.nbytes
 @property
 def cache_bytes(self):return sum(x.nbytes for x in self.cache.values())

def proof(seq,p):return hashlib.sha256(json.dumps([seq,0,p],separators=(',',':')).encode()).hexdigest()

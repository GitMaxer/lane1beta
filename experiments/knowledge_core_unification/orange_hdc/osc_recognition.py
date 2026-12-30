"""Independent order-p null-space carving recognition reference, no authority."""
import hashlib,json
import numpy as np

def require(c,m):
 if not c:raise ValueError(m)
def rng(seed,domain,key):
 x=hashlib.sha256(json.dumps([seed,domain,key],separators=(',',':')).encode()).digest();return np.random.default_rng(int.from_bytes(x[:16],'little'))
def normal(seed,domain,key,d):return rng(seed,domain,key).standard_normal(d)
def normalize(x):
 n=np.linalg.norm(x,axis=-1,keepdims=True);require(np.isfinite(n).all()and np.all(n>1e-10),'nonzero residual');return x/n
class CarvedTensor:
 def __init__(self,seed,d,p,vocab,ordered):
  require(type(seed)is int and type(d)is int and type(p)is int and type(vocab)is int and d>2 and p in(2,3)and 0<vocab<=4096 and type(ordered)is bool,'OSC geometry');self.seed=seed;self.d=d;self.p=p;self.vocab=vocab;self.ordered=ordered
  self.fillers=np.stack([[normalize(normal(seed,'filler',[i,j],d))for j in range(p)]for i in range(vocab)]).astype(np.float32);self.trace=np.zeros((d,)*p,dtype=np.float32)
 def basis(self,path):
  require(type(path)is tuple and 0<len(path)<self.d and all(type(x)is int for x in path),'bounded context path')
  keys=[(i,x) if self.ordered else x for i,x in enumerate(path)];keys=keys if self.ordered else sorted(set(keys));require(len(keys)<self.d,'rank budget');r=np.stack([normal(self.seed,'role',x,self.d)for x in keys]);q,s,_=np.linalg.svd(r.T,full_matrices=False);rank=int((s>1e-10).sum());require(rank==len(keys),'independent context');return q[:,:rank]
 def factors(self,path):
  u=self.basis(path);x=self.fillers.astype(np.float64);return normalize(x-(x@u)@u.T).astype(np.float32)
 def binding(self,path,j):
  require(type(j)is int and 0<=j<self.vocab,'candidate');f=self.factors(path)[j];return np.einsum('i,j->ij',*f)if self.p==2 else np.einsum('i,j,k->ijk',*f)
 def write(self,path,j):self.trace+=self.binding(path,j)
 def scores(self,path):
  z=self.factors(path)
  return np.einsum('ij,vi,vj->v',self.trace,z[:,0],z[:,1],optimize=True)if self.p==2 else np.einsum('ijk,vi,vj,vk->v',self.trace,z[:,0],z[:,1],z[:,2],optimize=True)
class OrderedMAP:
 def __init__(self,seed,d,vocab):
  self.seed=seed;self.d=d;self.vocab=vocab;self.fillers=np.stack([self.atom('filler',i)for i in range(vocab)]).astype(np.float32)/np.sqrt(d);self.trace=np.zeros(d,dtype=np.float32)
 def atom(self,dom,k):return rng(self.seed,dom,k).integers(0,2,self.d,dtype=np.int8)*2-1
 def mask(self,path):return np.prod(np.stack([self.atom('role',[i,x])for i,x in enumerate(path)]),axis=0,dtype=np.int8)
 def binding(self,path,j):return self.fillers[j]*self.mask(path)
 def write(self,path,j):self.trace+=self.binding(path,j)
 def scores(self,path):return self.fillers@(self.trace*self.mask(path))

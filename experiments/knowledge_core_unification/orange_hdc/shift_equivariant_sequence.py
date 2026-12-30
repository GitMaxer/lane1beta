"""Synthetic temporal sequence sketches with explicit shift tolerance."""
import numpy as np
from osc_recognition import rng,require
class SequenceSketch:
 def __init__(self,seed,d,vocab,radius=1,sigma=None):
  require(type(seed)is int and type(d)is int and d>0 and type(vocab)is int and vocab>0 and type(radius)is int and radius>0,'bounded temporal sketch');self.seed=seed;self.d=d;self.vocab=vocab;self.radius=radius;self.sigma=sigma;r=rng(seed,'position-frequency',d);self.phase=(r.uniform(-np.pi,np.pi,d)if sigma is None else r.normal(0,1/sigma,d));self.pos=np.exp(1j*self.phase).astype(np.complex64);self.atom=np.exp(1j*rng(seed,'sequence-token-atoms',[d,vocab]).uniform(-np.pi,np.pi,(vocab,d))).astype(np.complex64);self.kernel=np.sum(np.exp(1j*np.arange(radius)[:,None]*self.phase[None,:]),axis=0).astype(np.complex64)/np.float32(np.sqrt(radius))
 def encode(self,seq,origin=0):
  seq=np.asarray(seq);require(seq.ndim==1 and seq.dtype.kind in'iu'and np.all((seq>=0)&(seq<self.vocab))and type(origin)is int,'ordered source values');t=np.arange(len(seq))+origin;z=np.sum(self.atom[seq]*np.exp(1j*t[:,None]*self.phase[None,:]).astype(np.complex64),axis=0)*self.kernel;return z
 def shift(self,h,k):return h*np.exp(1j*k*self.phase).astype(np.complex64)
 @staticmethod
 def normalize(h):
  n=np.linalg.norm(h,axis=-1,keepdims=True);return h/np.maximum(n,1e-12)
 def matrix(self,seqs):return self.normalize(np.stack([self.encode(x)for x in seqs]))
 def scores(self,mat,seq,origin,max_shift=3):
  h=self.normalize(self.encode(seq,origin));z=np.stack([self.shift(h,k)for k in range(-max_shift,max_shift+1)]);return np.real(mat.conj()@z.T).max(axis=1)
class HybridSketch:
 def __init__(self,seed,d,vocab):self.a=SequenceSketch(seed,d//2,vocab,1);self.b=SequenceSketch(seed+999,d//2,vocab,3)
 def matrix(self,x):return self.a.matrix(x),self.b.matrix(x)
 def scores(self,m,seq,origin,max_shift=3):
  # Match one global shift for both channels, not independent cherry-picked maxima.
  h=self.a.normalize(self.a.encode(seq,origin));g=self.b.normalize(self.b.encode(seq,origin));z=np.stack([self.a.shift(h,k)for k in range(-max_shift,max_shift+1)]);y=np.stack([self.b.shift(g,k)for k in range(-max_shift,max_shift+1)]);return (.5*np.real(m[0].conj()@z.T)+.5*np.real(m[1].conj()@y.T)).max(axis=1)

def edit_distances(data,q):
 data=np.asarray(data);q=np.asarray(q);n,L=data.shape;prev=np.broadcast_to(np.arange(L+1,dtype=np.int16),(n,L+1)).copy()
 for i,x in enumerate(q,1):
  cur=np.empty_like(prev);cur[:,0]=i
  for j in range(1,L+1):cur[:,j]=np.minimum(np.minimum(prev[:,j]+1,cur[:,j-1]+1),prev[:,j-1]+(data[:,j-1]!=x))
  prev=cur
 return prev[:,-1]

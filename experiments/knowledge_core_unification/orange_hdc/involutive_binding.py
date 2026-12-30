"""Deterministic symmetric orthogonal signed swaps, physical adjoint equals forward."""
from dataclasses import dataclass
import hashlib,json
import numpy as np

@dataclass(frozen=True,slots=True)
class Involution:
 index:np.ndarray
 signs:np.ndarray
 def transform(self,v):
  x=np.asarray(v)
  if x.shape[-1]!=len(self.index)or x.dtype.kind not in 'fi':raise ValueError('feature geometry')
  return x[...,self.index]*self.signs

def _rng(seed,dim,scope):
 h=hashlib.sha256(json.dumps([seed,dim,*scope],ensure_ascii=False,separators=(',',':')).encode()).digest();return np.random.default_rng(int.from_bytes(h[:16],'little'))

def make(seed,dim,scope,mode):
 if type(seed)is not int or type(dim)is not int or not 1<=dim<=100000 or mode not in('raw','shared','sign','swap')or not isinstance(scope,(tuple,list))or not all(type(v)is str and v for v in scope):raise ValueError('binding declaration')
 r=_rng(seed,dim,('shared',)if mode=='shared'else scope);idx=np.arange(dim);signs=np.ones(dim,dtype=np.int8)
 if mode=='swap':
  perm=r.permutation(dim)
  for i in range(0,dim-1,2):
   a,b=perm[i:i+2];idx[a],idx[b]=b,a;signs[a]=signs[b]=int(r.integers(0,2))*2-1
  if dim%2:signs[perm[-1]]=int(r.integers(0,2))*2-1
 elif mode!='raw':signs=r.integers(0,2,dim,dtype=np.int8)*2-1
 if not np.array_equal(idx[idx],np.arange(dim))or not np.array_equal(signs[idx],signs):raise ArithmeticError('not self-inverse')
 idx.flags.writeable=False;signs.flags.writeable=False;return Involution(idx,signs)

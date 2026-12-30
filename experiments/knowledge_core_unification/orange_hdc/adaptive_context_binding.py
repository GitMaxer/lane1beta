"""Offline source-observed context code allocation, no existing code remap."""
from dataclasses import dataclass
import numpy as np
from involutive_binding import make,Involution
@dataclass(frozen=True,slots=True)
class Choice:
 context:str
 candidate:int
 transform:Involution
 max_cross:float

class Allocator:
 def __init__(self,seed,dim,candidates=16):
  if type(candidates)is not int or not 1<=candidates<=64 or type(seed)is not int or type(dim)is not int or dim<=0:raise ValueError('allocation budget')
  self.seed=seed;self.dim=dim;self.candidates=candidates;self.choices={};self.prior={}
 def _matrix(self,x):
  v=np.asarray(x,dtype=np.float64)
  if v.ndim!=2 or len(v)==0 or v.shape[1]!=self.dim or not np.all(np.isfinite(v))or len(v)>128:raise ValueError('prospective source physical rows')
  norm=np.linalg.norm(v,axis=1,keepdims=True)
  if np.any(norm<=0):raise ValueError('no eventless rows')
  return v/norm
 def code(self,context,i):return make(self.seed,self.dim,('allocation-v1',context,str(i)),'swap')
 def allocate(self,context,rows):
  if type(context)is not str or not context or context in self.choices or len(self.choices)>=64:raise ValueError('existing/invalid context allocation')
  x=self._matrix(rows);prior=np.concatenate(list(self.prior.values()),axis=0)if self.prior else None
  best=None
  for i in range(self.candidates if prior is not None else 1):
   t=self.code(context,i);z=t.transform(x);score=float(np.max(np.abs(z@prior.T)))if prior is not None else 0.
   if best is None or score<best.max_cross:best=Choice(context,i,t,score)
  self.choices[context]=best;self.prior[context]=best.transform.transform(x);return best

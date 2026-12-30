"""Exact adjoint source binding and packed candidate LUT; no authority."""
import ctypes
from pathlib import Path
import numpy as np
from osc_recognition import rng,require
from factorized_bipolar import FactorizedBipolar
from banked_bipolar import FastBank

def inverse_trace(s,path):
 require(type(s) in (FactorizedBipolar,FastBank) and type(path)is tuple and path and all(type(x)is int for x in path),'bounded exact source geometry');t=s.trace.astype(np.int32)
 for i,d in enumerate(s.shape):
  r=rng(s.seed,'factorized-bipolar-path',[path,i]);p=r.permutation(d);sgn=r.integers(0,2,d,dtype=np.int8)*2-1;shape=[1]*len(s.shape);shape[i]=d;t=np.take(t*sgn.reshape(shape),np.argsort(p),axis=i)
 return np.ascontiguousarray(t,dtype=np.int32)
class PackedLUT:
 def __init__(self,path):
  self.library=ctypes.CDLL(str(Path(path)));self.f=self.library.fb_scores;self.f.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*5+[ctypes.c_void_p];self.f.restype=ctypes.c_int
 def scores(self,s,path):
  t=inverse_trace(s,path);require(all(x.dtype==np.uint8 and x.flags.c_contiguous and x.shape==(s.vocab,d//8)for x,d in zip(s.books,s.shape)),'exact packed book');out=np.empty(s.vocab,dtype=np.int32);books=[x.ctypes.data for x in s.books]+[None]*(3-len(s.books));shape=list(s.shape)+[1]*(3-len(s.shape));code=self.f(t.ctypes.data,*books,len(s.shape),*shape,s.vocab,out.ctypes.data);require(code==0,f'packed score refused {code}');return out
 @staticmethod
 def temporary_bytes(s):return (s.shape[0]//8)*256*int(np.prod(s.shape[1:],dtype=np.int64))*4 + int(np.prod(s.shape[1:],dtype=np.int64))*4 + (s.shape[-1]if len(s.shape)==3 else 1)*4 + s.D*4

"""Compact skew-orthogonal role operator from a verified dense V33 operator.
Fixed signed matching + bounded low-rank correction of the polar factor.
"""
from __future__ import annotations
import numpy as np
from skew_role_operator_v33 import base_operator,geometry_check
from typed_geometry import require,sha
class PairOperator:
 def __init__(self):
  j=base_operator();p=[];q=[]
  for i in range(64):
   z=np.where(j[:,i]==1.)[0]
   if len(z):p.append(i);q.append(int(z[0]))
  self.p=np.asarray(p,dtype=np.int64);self.q=np.asarray(q,dtype=np.int64);require(len(p)==32 and len(set(p+q))==64,'signed perfect matching')
 def apply(self,x):
  x=np.asarray(x);require(x.shape[-1]==64 and np.isfinite(x).all(),'finite last dimension native64');y=np.empty_like(x);y[...,self.q]=x[...,self.p];y[...,self.p]=-x[...,self.q];return y
 def digest(self):return sha(self.p.astype('<i8').tobytes()+self.q.astype('<i8').tobytes())

class Compact:
 """Fixed pair operation + factorized residual, max rank16 (2*rank C).
 Dense source independently verified skew-orthogonal; held evidence gate
 remains external and may forbid active adaptation (V33 actual does).
 """
 def __init__(self,dense,rank_cap=16):
  require(type(rank_cap)is int and 0<=rank_cap<=32,'bounded compact rank');dense=np.asarray(dense,dtype=np.float64);require(dense.shape==(64,64),'dense source operator shape');geometry_check(dense);self.pairs=PairOperator();self.rank_cap=rank_cap;d=dense-base_operator();u,s,v=np.linalg.svd(d,full_matrices=False);rank=int((s>1e-12).sum());require(rank<=rank_cap,'dense correction exceeds declared compact capacity');self.rank=rank;self.left=np.zeros((64,rank_cap),dtype=np.float64);self.right=np.zeros((rank_cap,64),dtype=np.float64);self.left[:,:rank]=u[:,:rank]*s[:rank];self.right[:rank]=v[:rank];rec=base_operator()+self.left@self.right;err=float(np.max(np.abs(rec-dense)));require(err<1e-11,'compact reconstruction exact numerical tolerance');self.receipt=dict(rank=rank,rank_cap=rank_cap,tail=float(s[rank])if rank<len(s)else 0.,reconstruction_max_abs=err,geometry=geometry_check(rec),fixed_pair_digest=self.pairs.digest(),factor_sha=sha(self.left.astype('<f8').tobytes()+self.right.astype('<f8').tobytes()),dense_sha=sha(dense.astype('<f8').tobytes()),dense_coefficients=4096,compact_reserved_coefficients=128*rank_cap,compact_active_coefficients=128*rank)
 def apply(self,x):
  x=np.asarray(x,dtype=np.float64);return self.pairs.apply(x)+(x@self.right.T)@self.left.T
 def apply_active(self,x):
  x=np.asarray(x,dtype=np.float64);return self.pairs.apply(x)+(x@self.right[:self.rank].T)@self.left[:,:self.rank].T

class SkewCompact:
 """One shared orthonormal residual basis plus small skew matrix upper
 triangle. Delta=J'-J is skew, so row and column spaces are the same.
 Persistence uses rank_cap*64 + rank_cap*(rank_cap-1)/2 float64 values.
 """
 def __init__(self,dense,rank_cap=16):
  dense=np.asarray(dense,dtype=np.float64);require(dense.shape==(64,64)and type(rank_cap)is int and 0<=rank_cap<=32,'exact dense operator and cap');geometry_check(dense);self.pairs=PairOperator();self.rank_cap=rank_cap;d=dense-base_operator();u,s,_=np.linalg.svd(d,full_matrices=False);rank=int((s>1e-12).sum());require(rank<=rank_cap,'skew basis rank capacity');self.rank=rank;self.basis=np.zeros((64,rank_cap));self.basis[:,:rank]=u[:,:rank];k=self.basis.T@d@self.basis;k=(k-k.T)/2;tri=np.triu_indices(rank_cap,1);self.upper=k[tri].copy();self.k=np.zeros_like(k);self.k[tri]=self.upper;self.k-=self.k.T;rec=base_operator()+self.basis@self.k@self.basis.T;err=float(np.max(np.abs(rec-dense)));require(err<1e-11,'skew compact exact reconstruction');self.receipt=dict(rank=rank,rank_cap=rank_cap,reconstruction_max_abs=err,geometry=geometry_check(rec),fixed_pair_digest=self.pairs.digest(),factor_sha=sha(self.basis.astype('<f8').tobytes()+self.upper.astype('<f8').tobytes()),dense_sha=sha(dense.astype('<f8').tobytes()),dense_coefficients=4096,compact_reserved_coefficients=64*rank_cap+rank_cap*(rank_cap-1)//2,compact_active_coefficients=64*rank+rank*(rank-1)//2,runtime_small_matrix_coefficients=rank_cap*rank_cap)
 def apply(self,x):
  x=np.asarray(x,dtype=np.float64);return self.pairs.apply(x)+((x@self.basis)@self.k.T)@self.basis.T

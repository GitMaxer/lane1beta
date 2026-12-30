"""Research-only incremental orthogonal span; never an authority cache."""
import numpy as np
def dense(H,z):
 _,s,V=np.linalg.svd(H,full_matrices=False)
 r=int((s>1e-10*max(1.,s[0])).sum()) if len(s) else 0
 B=V[:r];return z-B.T@(B@z),r
class Span:
 def __init__(self,source):
  H=np.asarray(source,dtype=np.float64)
  if H.ndim!=2 or len(H)==0 or not np.isfinite(H).all():raise ValueError("finite owner source")
  self.source=H.copy();self.source.flags.writeable=False
  _,s,V=np.linalg.svd(H,full_matrices=False);self.rank=int((s>1e-10*max(1.,s[0])).sum())
  self.B=V[:self.rank].copy();self.teacher=np.empty((0,H.shape[1]))
  self.ambiguous=False;self.fallbacks=0
 def project(self,source,teacher,z):
  H=np.asarray(source,dtype=np.float64);T=np.asarray(teacher,dtype=np.float64);z=np.asarray(z,dtype=np.float64)
  if H.shape!=self.source.shape or not np.array_equal(H,self.source) or T.ndim!=2 or T.shape[1:]!=H.shape[1:] or z.shape!=H.shape[1:] or not np.isfinite(T).all() or not np.isfinite(z).all():raise ValueError("owner source or finite dimension changed")
  if len(T)<len(self.teacher) or not np.array_equal(T[:len(self.teacher)],self.teacher):raise ValueError("teacher history not append-only")
  for h in T[len(self.teacher):]:
   r=h.copy()
   for _ in range(2):r-=self.B.T@(self.B@r)
   n=np.linalg.norm(r)
   # Conservative uncertainty window: no inferential rank promotion.
   if n>1e-7*max(1.,np.linalg.norm(h)):
    self.B=np.vstack((self.B,r/n))
   elif n>1e-12*max(1.,np.linalg.norm(h)):self.ambiguous=True
  self.teacher=T.copy()
  r=z-self.B.T@(self.B@z)
  allH=np.vstack((self.source,T))
  # Verify retained/discarded rank against the *current* dense
  # relative cutoff on a small projected matrix. Conservative
  # Weyl perturbation enclosure plus arithmetic allowance.
  C=allH@self.B.T
  ss=np.linalg.svd(C,compute_uv=False)
  eps=np.finfo(np.float64).eps
  ortho_error=np.max(np.abs(self.B@self.B.T-np.eye(len(self.B))),initial=0)
  # Spectral norm <= Frobenius norm; B's isometry error is
  # bounded by its Gram entry max times basis rank.
  delta=np.linalg.norm(allH-C@self.B)+np.linalg.norm(C)*len(self.B)*ortho_error+64*eps*max(allH.shape)*np.linalg.norm(allH)
  rank_safe=(len(ss)==0 and np.linalg.norm(allH)<1e-10)or (len(ss)>0 and ss[-1]-delta>1e-10*max(1.,ss[0]+delta) and (len(self.B)==min(allH.shape) or delta<1e-10*max(1.,ss[0]-delta)))
  if self.ambiguous or not rank_safe or np.max(np.abs(allH@r))>=1e-8 or ortho_error>1e-9:
   self.fallbacks+=1;return dense(allH,z)
  return r,len(self.B)

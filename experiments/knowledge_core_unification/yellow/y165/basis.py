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
  if self.ambiguous or np.max(np.abs(allH@r))>=1e-8 or np.max(np.abs(self.B@self.B.T-np.eye(len(self.B))),initial=0)>1e-9:
   self.fallbacks+=1;return dense(allH,z)
  return r,len(self.B)

"""Exact powers of the native signed-permutation structural position operator."""
import numpy as np
class SignedPowers:
 def __init__(self,permutation,signs):
  p=np.asarray(permutation);s=np.asarray(signs)
  if p.shape!=(64,) or s.shape!=(64,) or sorted(p.tolist())!=list(range(64)) or not np.isin(s,[-1.,1.]).all():raise ValueError('invalid signed permutation')
  self.powers=[(p.copy(),s.copy())]
 def apply(self,v,n):
  if type(n) is not int or n<0 or np.asarray(v).shape!=(64,):raise ValueError('invalid position')
  j=0;out=np.asarray(v)
  while n:
   if j>=len(self.powers):
    p,s=self.powers[-1];self.powers.append((p[p],s*s[p]))
   p,s=self.powers[j]
   if n&1:out=out[p]*s
   n>>=1;j+=1
  return out

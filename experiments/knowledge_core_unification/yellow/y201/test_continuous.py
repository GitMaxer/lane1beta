import numpy as np
import pytest
from continuous import maximize
def brute(g,s):
 a=[0.,1.]
 for i in range(len(s)):
  for j in range(i):
   if s[i]!=s[j]:
    k=(g[j]-g[i])/(s[i]-s[j])
    if 0<=k<=1:a.append(k)
 return max(float(np.min(g+k*s))for k in a)
def test_interior_and_endpoints():
 for g,s,x in [([0.,1.],[2.,-1.],1/3),([0.,1.],[1.,2.],1.),([0.,1.],[-1.,2.],0.)]:
  a,v,ub=maximize(g,s); assert abs(a-x)<1e-10 and abs(v-brute(np.array(g),np.array(s)))<1e-10 and ub>=v
def test_ties_and_random_brute():
 rng=np.random.default_rng(4137)
 for _ in range(100):
  g=rng.normal(size=16);s=rng.normal(size=16);a,v,ub=maximize(g,s);best=brute(g,s);assert abs(v-best)<1e-10 and best<=ub+1e-12
 for g,s in [([0.,0.],[1.,-1.]),([0.,0.],[0.,0.]),([0.,0.,1.],[0.,.1,-1.])]:
  a,v,ub=maximize(g,s);assert abs(v-brute(np.array(g),np.array(s)))<1e-10
def test_reject():
 with pytest.raises(ValueError):maximize([np.nan],[0.])

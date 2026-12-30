import numpy as np
import pytest
from witness import prune,build
def test_exact_line_pruning():
 r=np.random.default_rng(42)
 for _ in range(10):
  p=r.normal(size=1000);s=r.normal(size=1000);v=prune(p,s,1.)
  for t in np.linspace(-1,1,97):assert abs(v.value(t)-np.min(p+s*t))<1e-12
def test_ties_and_domain():
 p=np.array([0.,0.,1.]);s=np.array([1.,1.,0.]);v=prune(p,s,1.);assert len(v.p)>=2 and not v.p.flags.writeable and not v.s.flags.writeable
 with pytest.raises(ValueError):v.value(1.1)
def test_bound_max_radius():
 W=np.zeros((4,5),np.float32);Q=np.eye(4);S=Q@W;e=np.arange(5,dtype=np.float32)*.01;x=np.ones(4,np.float32);y=np.arange(4);v,b=build(S,Q,y,e,.1,np.ones(5),x)
 z=x*.5;l,h=v.evaluate(z);g=S+.1*np.outer(Q@z,e);gaps=g[np.arange(4),y,None]-g;gaps[np.arange(4),y]=np.inf;assert np.all(l<=gaps.min(1))and np.all(h>=gaps.min(1))

def test_overflow_refusal():
 with pytest.raises(ValueError):prune(np.array([1e300,1.]),np.array([1e300,1.]),1e100)

import numpy as np
import pytest
from order_dp import scores,exact,enumerate_paths,value
def test_exact_path():
 rng=np.random.default_rng(42);Q=rng.normal(size=(8,10));g=[0]*4+[1]*4
 for c in (False,True):
  a,r,b=scores(Q,c);v,p,n=exact(a,r,b,g);d=enumerate_paths(a,r,b,g,{"best":p})
  assert d["count"]==576 and abs(d["max"]-v)<1e-12 and [g[i]for i in p]==[0,1]*4
def test_ties():
 Q=np.ones((4,3));a,r,b=scores(Q);v,p,_=exact(a,r,b,[0,0,1,1]);assert p==(0,2,1,3)
 with pytest.raises(ValueError):scores(Q,True)
def test_unbalanced():
 a,r,b=scores(np.eye(4))
 with pytest.raises(ValueError):exact(a,r,b,[0,0,0,1])

import numpy as np
import pytest
from position import SignedPowers
@pytest.mark.parametrize('seed',[1,17,113])
def test_exact_powers(seed):
 r=np.random.default_rng(seed);p=r.permutation(64);s=r.choice([-1.,1.],64);v=r.normal(size=64)
 op=SignedPowers(p,s)
 for n in (0,1,7,64,127,1024,4096):
  slow=v.copy()
  for _ in range(n):slow=slow[p]*s
  assert np.array_equal(slow,op.apply(v,n))
def test_invalid():
 with pytest.raises(ValueError):SignedPowers(np.zeros(64,dtype=int),np.ones(64))
 op=SignedPowers(np.arange(64),np.ones(64))
 with pytest.raises(ValueError):op.apply(np.ones(64),-1)
 with pytest.raises(ValueError):op.apply(np.ones(64),True)

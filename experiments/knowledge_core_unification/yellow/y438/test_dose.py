import numpy as np
import pytest
from .dose import quantize,slot_sham,actual_exact

def test_exact_per_slot_and_nonzero_support():
    a=np.zeros((3,8),dtype='f4');a[0,[1,3,5]]=[.001,1e-10,.15];a[1,[1,5]]=[.117,.027];q,u=quantize(a);s=slot_sham(q,(1,3,5))
    assert np.array_equal(q>0,a>0)
    assert np.array_equal((s.astype('f8')*2**22).sum(1),u.sum(1))
    assert np.array_equal(np.sort(s,axis=1),np.sort(q,axis=1))
    assert not np.array_equal(q,s)
    assert actual_exact(np.zeros_like(q),q)
    assert not actual_exact(np.full_like(q,1e8),q)

def test_adversarial():
    a=np.ones((1,4),dtype='f4')
    with pytest.raises(ValueError):slot_sham(a,(0,1))
    a[0,2]=np.nan
    with pytest.raises(ValueError):quantize(a)

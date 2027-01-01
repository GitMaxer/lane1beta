import numpy as np
import pytest
from .weighted import schedule
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec

def test_fixed_slot_budget_nonzero_support():
 c=(BranchCodec(tuple(range(16)),tuple(range(7)),(1.,)*7,16,7,'a'*64),BranchCodec(tuple(range(16)),tuple(range(7)),(1.,)*7,16,7,'b'*64))
 f=np.zeros((2,128));f[:,:16]=np.linspace(.1,1,16);a,_,m=schedule(c,f,np.array([.1,.1,.1,.1,.3,.1,.1,.1]));b,_,n=schedule(c,f,np.ones(8)/8);sh,_,o=schedule(c,f,np.ones(8)/8,sham=True)
 assert m==n==o and np.array_equal(np.sum(a[0],axis=1,dtype='f8'),np.sum(b[0],axis=1,dtype='f8'))
 assert np.array_equal(np.sort(sh[1],axis=1),np.sort(b[1],axis=1));assert not a[0][0].any()
 with pytest.raises(ValueError):schedule(c,f,np.array([0,.1,.1,.1,.4,.1,.1,.1]))

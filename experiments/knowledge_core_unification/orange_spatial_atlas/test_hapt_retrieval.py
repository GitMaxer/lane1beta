import numpy as np
from .benchmark_hapt_retrieval import gate,panel

def test_gate_refuses_low_precision():
    assert gate((np.zeros(12,bool),None,np.ones(12),None)) is None
    t=gate((np.ones(12,bool),None,np.full(12,.1),None))
    assert t is not None

def test_same_subject_excluded():
    x=np.arange(6.)[:,None];raw=x.copy();user=np.array([0,0,1,1,2,2])
    ok,top,gap,regret=panel(np.arange(6),user,x,raw,lambda a,b:-np.sum((a-b)**2,axis=1))
    assert ok.all() and top.all() and np.all(regret==0) and np.isfinite(gap).all()

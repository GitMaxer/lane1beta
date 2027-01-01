import numpy as np
from .adaptive_role_read import choose_gate,admit

def test_cal_unknown_refuses():
    k=np.r_[np.ones(10,bool),np.zeros(10,bool)];c=k.copy()
    assert choose_gate(np.ones(20)*.4,np.ones(20)*.2,c,k) is None
    g=choose_gate(np.r_[np.ones(10)*.8,np.ones(10)*.2],np.ones(20)*.2,c,k)
    assert g and admit(g,.8,.2) and not admit(g,.2,.2)

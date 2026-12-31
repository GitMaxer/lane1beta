import numpy as np
from .dual_harmonic_metric import qualify,apply

def test_select_or_refuse_without_changing_base():
    f=np.array([[-.001,.01,1],[.001,-.012,-1],[.1,.2,1]])
    gate=qualify(f,f.copy(),f.copy());assert gate.status=='selected'
    np.testing.assert_array_equal(apply(gate,f[:,0],f[:,1]),f[:,1]*[1,1,0]+[0,0,.1])
    bad=np.array([[.001,-.012,1],[-.001,.01,1]])
    rejected=qualify(f,bad,f.copy());assert rejected.status=='cal_rejected'
    np.testing.assert_array_equal(apply(rejected,bad[:,0],bad[:,1]),bad[:,0])
    tie=np.array([[.001,-.012,0],[-.001,.01,1]])
    assert qualify(f,f.copy(),tie).status=='retention_rejected'

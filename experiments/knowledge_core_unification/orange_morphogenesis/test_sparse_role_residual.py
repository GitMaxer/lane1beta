import numpy as np
from .sparse_role_residual import fit_model,candidate,qualify,predict,overlaps

def make(n,start):
    a=np.stack([[1,2,3,4,i]for i in range(start,start+n)]);b=a.copy();b[:,0]=9;return a,b

def test_observed_replacement_and_independent_veto():
    a,b=make(32,32);model=fit_model(a,b);f,g=make(8,80);c,d=make(8,100);pol=qualify(model,(f,g),(c,d));assert pol.reason=='qualified';pred=predict(model,pol,c);assert np.all(overlaps(pred,d)==5);assert np.all(overlaps(pred,c)==4) # bounded one replacement
    bad=qualify(model,(f,g),(c,c));assert bad.reason=='cal_rejected';np.testing.assert_array_equal(predict(model,bad,c),c)

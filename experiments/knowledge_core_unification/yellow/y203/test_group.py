import numpy as np
import pytest
from group import solve
def test_conflicting_groups():
 g=np.array([0.,0.]);S=np.array([[2.,-1.,0.,0.],[-1.,2.,0.,0.]])
 a,m,p,u=solve(g,S,np.ones(4));assert p==pytest.approx(1) and u==pytest.approx(1)and m>=1-1.1e-6 and np.all(a[:2]>=.99999)and np.all(a[2:]==0)
def test_interior_tie_and_zero_norm():
 g=np.array([0.,1.]);S=np.array([[2.,0.,0.,0.],[-1.,0.,0.,0.]])
 a,m,p,u=solve(g,S,np.array([1.,0.,0.,0.]));assert p==pytest.approx(2/3)and 0<=u-p<1e-8 and a[0]==pytest.approx(1/3,abs=1e-6)
def test_bad_shape():
 with pytest.raises(ValueError):solve(np.zeros(2),np.zeros((2,3)),np.zeros(4))

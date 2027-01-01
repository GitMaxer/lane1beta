import numpy as np
import pytest
from recovery import Chronology,floor_cap,margins
def test_chronological_earned_recovery():
 K=("a","b");c=Chronology(K);c.observe(K,np.array([-.2,.3]));assert c.eligible(K,np.array([-.2,.3])).tolist()==[False,False]
 c.observe(K,np.array([.03,.3]));assert c.eligible(K,np.array([.03,.3])).tolist()==[True,False]
 with pytest.raises(ValueError):c.eligible(K,np.array([.04,.3]))
 with pytest.raises(ValueError):c.observe(("b","a"),np.array([.03,.3]))
def test_selective_cap_no_old_floor():
 S=np.array([[.03,0.,-.1],[.3,0.,-.1]])
 D=np.array([[-.1,0.,0.],[-1.,0.,0.]])
 e=np.array([True,False]);a=floor_cap(S,D,np.array([0,0]),e,.01)
 assert abs(a-.2)<2e-6 and margins(S+a*D,np.array([0,0]))[0]>=.01
 assert floor_cap(S,D,np.array([0,0]),np.array([False,False]),.01)==1
def test_preserve_existing_below_floor():
 S=np.array([[.005,0.]])
 D=np.array([[-.1,0.]])
 assert floor_cap(S,D,np.array([0]),np.array([True]),.01)==0
 with pytest.raises(ValueError):floor_cap(S,D,np.array([0]),np.array([True]),float("nan"))

import numpy as np
from .audit import identify,ridge

def test_exact_ties_refuse():
    a=np.zeros((4,2,3));r=identify(a,a);assert r['correct']==0 and r['refused']==8
    b=np.repeat(np.eye(4)[:,None,:],2,axis=1);r=identify(b,b);assert r['correct']==8

def test_zero_gram_and_no_held_fit():
    x=np.zeros((4,3));y=np.arange(12.).reshape(4,3)+1;t=np.ones((2,3));z=np.ones((2,3));r=ridge(x,y,t,z);assert r['reg']==0 and r['mse']==r['baseline_mse']
    a=np.eye(4);r=ridge(a,a,a,a);assert r['mse']<r['baseline_mse']

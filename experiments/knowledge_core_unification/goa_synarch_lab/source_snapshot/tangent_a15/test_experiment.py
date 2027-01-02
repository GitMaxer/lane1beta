import numpy as np
from experiment import panel
from bounds_a08 import assess

def test_declared_error_minimum():
 for e in [.0001,.001,.01]:
  for L in [.2,1.]:
   h=2*np.sqrt(e/L)
   b=lambda t: L*t/2+2*e/t
   assert all(b(h)<=b(s)+1e-12 for s in [.01,.1,.5])

def test_valid_bounds():
 for e in [.0001,.01]:
  for L in [.2,1.]:
   for delta in [.02,.5]:
    r=panel(42,16,e,L,delta,True,16,32,'near')['result']
    for m in ['h001','h01','h05','balanced']:
     assert r[m]['wrong']==r[m]['bound_viol']==0
     assert r[m]['reads']==9

def test_taylor_remainder_necessary():
 # Scalar movement with f(z)=a*z - L*z²/2, L=1. At z=0 J=a=.1.
 # Exact local tangent picks positive y, actual δ=.5 movement is negative.
 a=.1;L=1.;delta=.5
 true=a-L*delta/2
 truth=np.array([[true,-true]])
 center=np.array([[a,-a]])
 assert assess(center,center,truth)['wrong']==1
 rad=L*delta/2
 assert assess(center-rad,center+rad,truth)['cert']==0

if __name__=='__main__':
 test_declared_error_minimum();test_valid_bounds();test_taylor_remainder_necessary()
 print('3/3 tests PASS')

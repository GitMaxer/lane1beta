import numpy as np
from experiment import interval,panel
from bounds_a08 import unit,assess

def test_general_bounds():
 for M in [1,2,4]:
  for n in [(0,0,0,0),(.03,.005,.02,.02)]:
   r=panel(44,16,M,n,True,16,32,'near')
   assert all(r['result'][m]['bound_viol']==r['result'][m]['wrong']==0 for m in ['general','free_residual'])

def test_adversarial_cue_noise():
 X=Y=np.eye(2);q=unit(np.array([[-.005,1.]]));qt=unit(np.array([[.005,1.]]))
 y=np.array([[1.,0.],[-1.,0.]])
 e=float(np.linalg.norm(q-qt))+1e-8
 truth=qt@y.T
 lo,hi=interval(X,Y,q,y,1,0,0,e,0,'target_only_ablation')
 assert assess(lo,hi,truth)['wrong']==1
 lo,hi=interval(X,Y,q,y,1,0,0,e,0,'general')
 assert assess(lo,hi,truth)['cert']==0
 assert assess(lo,hi,truth)['bound_viol']==0

def test_incompatible_norm_refuses():
 X=np.eye(2);Y=4*X;q=X
 try:interval(X,Y,q,q,1,0,0,0,0,'general')
 except ValueError:return
 raise AssertionError('incompatible declared norm accepted')

if __name__=='__main__':
 test_general_bounds();test_adversarial_cue_noise();test_incompatible_norm_refuses()
 print('3/3 tests PASS')

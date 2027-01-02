import unittest,numpy as np,torch
from relative_credit import fit,tensorize,objective
class Relative(unittest.TestCase):
 def test_fit_pair(self):
  n=8;u=np.arange(n,dtype=float);u-=u.mean();u/=np.linalg.norm(u);d=np.roll(u,2);d-=d.mean();d-=u*(d@u);d/=np.linalg.norm(d)
  f=np.zeros(67);f[0]=1;g=np.ones(n)*2.;m=np.zeros(n);sign=np.zeros(n);sign[0]=1
  def end(f):return dict(basis=np.stack((u,d),1),feature=f,direction=d,base=g,coef=1.,target=g,sign=np.zeros(n),weight=np.ones(n),margin=m,slope=np.ones(n),actual=g+d,ctx_sign=np.zeros(n),ctx_target=m,ctx_weight=np.zeros(n))
  r=dict(endpoints=[end(f),end(-f)],role_sign=sign,role_target=np.ones(n)*.1,role_weight=sign)
  M,x=fit([r],np.empty((67,0)),n,.4,steps=30);self.assertLess(x['rank'],x['before']);self.assertLessEqual(M.norm,.4+1e-9)
 def test_context_penalty(self):
  n=8;d=np.zeros(n);d[0]=1;d[1]=-1;d/=np.linalg.norm(d);g=np.ones(n)*2.;f=np.zeros(67);f[0]=1;z=np.zeros(n)
  r=dict(basis=d[:,None],feature=f,direction=d,base=g,coef=1.,target=g,sign=z,weight=z,margin=z,slope=np.ones(n),actual=g+d,ctx_sign=np.ones(n),ctx_target=np.ones(n)*.1,ctx_weight=np.ones(n))
  x=dict(endpoints=[r,r],role_sign=z,role_target=z,role_weight=z);data=tensorize([x],n);M=torch.zeros(n,67,dtype=torch.float64)
  self.assertGreater(float(objective(M,data,1.)),float(objective(M,data,0.)))

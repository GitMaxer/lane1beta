import unittest,numpy as np,torch
from receptive_transport import physical_to_rank
from transport_inverse_credit import pack_rows,geometry
from receptor import normal_residual
class Transport(unittest.TestCase):
 def test_bijection(self):
  p=physical_to_rank([.1,.9,.4,.4]);np.testing.assert_equal(p,[3,0,1,2]);self.assertEqual(len(set(p)),4)
 def test_differentiable_parity(self):
  rng=np.random.default_rng(42);n=64;X=rng.normal(size=(n,3));X-=X.mean(0);Q=np.linalg.qr(X)[0];d=Q[:,1]
  f=rng.normal(size=67);f/=np.linalg.norm(f);M=rng.normal(size=(n,67))*.05;o=rng.random(n)>.4;w=rng.random(n);b=np.ones(n)*2.;c=.5
  rows=[dict(basis=Q,feature=f,direction=d,base=b,coef=c,target=b,sign=np.ones(n),weight=np.ones(n),opened=o,state_weight=w)]
  data=pack_rows(rows,n);raw=(M@f)[physical_to_rank(w)];r=normal_residual(raw,Q);r*=min(1.,.55/max(np.linalg.norm(r),1e-30));y=b+c*(d+r)/np.linalg.norm(d+r)
  np.testing.assert_allclose(geometry(torch.tensor(M),data,'rank').numpy()[0],y,atol=1e-12,rtol=0.)

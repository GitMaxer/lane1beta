import unittest,numpy as np,torch
from open_inverse_credit import pack_rows,geometry
from open_tangent import supported_residual
class OpenInverse(unittest.TestCase):
 def test_policy_parity(self):
  rng=np.random.default_rng(42);n=64
  X=rng.normal(size=(n,3));X-=X.mean(0);Q=np.linalg.qr(X)[0];d=Q[:,1]
  f=rng.normal(size=67);f/=np.linalg.norm(f);M=rng.normal(size=(n,67))*.05
  o=rng.random(n)>.4;w=rng.random(n);b=np.ones(n)*2.;c=.5
  rows=[dict(basis=Q,feature=f,direction=d,base=b,coef=c,target=b,sign=np.ones(n),weight=np.ones(n),opened=o,state_weight=w)]
  data=pack_rows(rows,n)
  res,used=supported_residual(M@f,Q,w,o,'open')
  y=b+c*(d+res)/np.linalg.norm(d+res)
  np.testing.assert_allclose(geometry(torch.tensor(M),data).numpy()[0],y,atol=1e-12,rtol=0.)
 def test_fallback_parity(self):
  rng=np.random.default_rng(31);n=64;X=rng.normal(size=(n,3));X-=X.mean(0);Q=np.linalg.qr(X)[0];d=Q[:,1]
  f=np.ones(67)/np.sqrt(67);M=rng.normal(size=(n,67))*.02;o=np.zeros(n,bool);w=np.ones(n);b=np.ones(n)*2.
  data=pack_rows([dict(basis=Q,feature=f,direction=d,base=b,coef=.5,target=b,sign=np.ones(n),weight=np.ones(n),opened=o,state_weight=w)],n)
  torch.testing.assert_close(geometry(torch.tensor(M),data,'open'),geometry(torch.tensor(M),data,'static'),atol=0.,rtol=0.)

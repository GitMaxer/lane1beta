import unittest,numpy as np,torch
from block_receptive_transport import branch_groups,block_rank
from block_inverse_credit import pack_rows,geometry
from receptor import normal_residual
class BlockTransport(unittest.TestCase):
 def test_bijection_block(self):
  w=np.array([.1,.9,.4,.4,.5]);g=np.array([0,1,0,1,1]);p=block_rank(w,g);np.testing.assert_equal(g[p],g);self.assertEqual(len(set(p)),5);np.testing.assert_equal(p,[2,1,0,4,3])
 def test_differentiable_parity(self):
  rng=np.random.default_rng(42);n=64;X=rng.normal(size=(n,3));X-=X.mean(0);Q=np.linalg.qr(X)[0];d=Q[:,1]
  f=rng.normal(size=67);f/=np.linalg.norm(f);M=rng.normal(size=(n,67))*.05;o=rng.random(n)>.4;w=rng.random(n);b=np.ones(n)*2.;c=.5;g=branch_groups(rng.random((n,7)))
  row=dict(basis=Q,feature=f,direction=d,base=b,coef=c,target=b,sign=np.ones(n),weight=np.ones(n),opened=o,state_weight=w,groups=g)
  data=pack_rows([row],n);raw=(M@f)[block_rank(w,g)];r=normal_residual(raw,Q);r*=min(1.,.55/max(np.linalg.norm(r),1e-30));y=b+c*(d+r)/np.linalg.norm(d+r)
  np.testing.assert_allclose(geometry(torch.tensor(M),data,'block').numpy()[0],y,atol=1e-12,rtol=0.)

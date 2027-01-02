import unittest,numpy as np
from state_conditioned_receptor import conditioned_residual,state_pack,PolicyMap,scoped_state_readout
from receptor import Receiver,DIM,receiver_pack
class StateConditioned(unittest.TestCase):
 def test_equal_norm_and_orthogonal(self):
  rng=np.random.default_rng(42);n=64;q=np.linalg.qr(rng.normal(size=(n,3)))[0];r=rng.normal(size=n);w=rng.random(n);base,_=conditioned_residual(r,q,w,'static');a,used=conditioned_residual(r,q,w,'conditioned');self.assertTrue(used);self.assertAlmostEqual(np.linalg.norm(a),np.linalg.norm(base),places=12);np.testing.assert_allclose(q.T@a,0,atol=1e-12);self.assertGreater(np.linalg.norm(a-base),1e-3)
 def test_zero_weight_fallback(self):
  r=np.arange(8,dtype=float);q=np.empty((8,0));base,_=conditioned_residual(r,q,np.ones(8),'static');a,used=conditioned_residual(r,q,np.zeros(8),'conditioned');self.assertFalse(used);np.testing.assert_array_equal(a,base)
 def test_static_parity(self):
  rng=np.random.default_rng(12);n=64;g=rng.uniform(1,2,n).astype('float32');a=rng.random((n,7));b=rng.normal(size=7);ff=rng.normal(size=(n,64));c=rng.normal(size=(7,64));w=rng.random(n);m=Receiver(rng.normal(size=(n,1))*.02,rng.normal(size=(DIM,1)));x,angle,_,_=receiver_pack(g,a,b,ff,c,w,{'x':m});y,angle2,_,_=state_pack(g,a,b,ff,c,w,{'x':m});self.assertEqual(angle,angle2);np.testing.assert_array_equal(x['x'],y['x'])
 def test_matched_physical_geometry(self):
  rng=np.random.default_rng(16);n=64;g=rng.uniform(1,2,n).astype('float32');a=rng.random((n,7));b=rng.normal(size=7);ff=rng.normal(size=(n,64));c=rng.normal(size=(7,64));w=rng.random(n);m=Receiver(rng.normal(size=(n,1))*.02,rng.normal(size=(DIM,1)));pol={k:PolicyMap(m,k,17) for k in ('static','conditioned','shuffled')};y,ang,d,diag=state_pack(g,a,b,ff,c,w,pol);self.assertGreater(ang,0.);self.assertTrue(diag['conditioned']['conditioned']);self.assertAlmostEqual(diag['residual_norm']['static'],diag['residual_norm']['conditioned'],places=12);self.assertAlmostEqual(diag['residual_norm']['static'],diag['residual_norm']['shuffled'],places=12)
  for v in y.values():self.assertAlmostEqual(v.astype(float).sum(),g.astype(float).sum(),places=5);self.assertAlmostEqual(np.linalg.norm(v.astype(float)),np.linalg.norm(g.astype(float)),places=5)
 def test_scope_rollback(self):
  import receiver_adapter
  old=receiver_adapter.receiver_pack
  with scoped_state_readout():self.assertIs(receiver_adapter.receiver_pack,state_pack)
  self.assertIs(receiver_adapter.receiver_pack,old)
if __name__=='__main__':unittest.main()

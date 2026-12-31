import unittest,numpy as np,torch
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.core.local_rng import configure_noise_stream
from .local import propose,clone_pool,arr
class Test(unittest.TestCase):
 def test_counterfactual(self):
  torch.manual_seed(1249);p=USNeuronPool(128,USNeuronCfg(stochastic=True));p.reset_state(1);configure_noise_stream(p,129,'test');p.v_s+=torch.linspace(-2,20,128)
  a=torch.ones(1,128)*.2+torch.linspace(.8,0,128);z=torch.zeros_like(a);i=torch.full_like(a,1.5);orig=p.v_s.clone();rng=torch.random.get_rng_state().clone()
  cur,rec=propose(p,(a,z,z,i),{},zone=0)
  self.assertIsNotNone(cur);self.assertTrue(torch.equal(p.v_s,orig));self.assertTrue(torch.equal(torch.random.get_rng_state(),rng))
  o=p.step(a,z,z,torch.as_tensor(cur).reshape(1,-1));self.assertEqual(int(o.s.sum()),rec['base_count'])
  predicted=rec['gap']+rec['slope']*(cur-1.5);np.testing.assert_allclose(arr(o.v_s_pre_reset)-arr(o.theta_eff),predicted,atol=2e-5,rtol=0.)
if __name__=='__main__':unittest.main()

import unittest,torch,copy
from .physiological_threshold_shift import threshold_shift_context
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
class TestThresholdShift(unittest.TestCase):
    def test_native_margin_offset(self):
        a=USNeuronPool(8,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False));b=copy.deepcopy(a);c=copy.deepcopy(a);a.reset_state(1);b.reset_state(1);c.reset_state(1);q=torch.ones(1,8)*.5;z=torch.zeros(1,8);x=a.step(q,z,z,z);b.orange_threshold_offset=0.;c.orange_threshold_offset=.25
        with threshold_shift_context(USNeuronPool):
            v=b.step(q,z,z,z);y=c.step(q,z,z,z)
        self.assertTrue(torch.equal(x.s,v.s));self.assertTrue(torch.equal(x.v_s_pre_reset,v.v_s_pre_reset));torch.testing.assert_close(y.theta_eff,x.theta_eff-.25);self.assertTrue(torch.equal(y.v_s_pre_reset,x.v_s_pre_reset))
        with threshold_shift_context(USNeuronPool):
            c.orange_threshold_offset=2.
            with self.assertRaises(ValueError):c.step(q,z,z,z)

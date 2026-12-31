import unittest,copy
from types import SimpleNamespace
import torch
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from run import cap_window,driver
class TestNativeWindow(unittest.TestCase):
    def make(self):
        p=USNeuronPool(5,USNeuronCfg(stochastic=False));p.reset_state(1)
        core=SimpleNamespace(chemistry=SimpleNamespace(tick=0),moe_cortex=SimpleNamespace(columns=[SimpleNamespace(pyr=p)]))
        return core,p
    def test_scoped_real_pool_step(self):
        c,p=self.make();r=[];a=torch.ones(1,5);z=torch.zeros_like(a)
        def original(**kw):
            self.assertEqual(p.basal_rise_cap_ms,4.)
            for _ in range(4):p.step(a,z,z);c.chemistry.tick+=1
        cap_window(c,4.,True,r,original)(cortical_learning=True,extra_windows=0)
        self.assertEqual(r,[4]);self.assertFalse(hasattr(p,"basal_rise_cap_ms"))
    def test_refuse_extra_dwell(self):
        c,p=self.make()
        with self.assertRaises(RuntimeError):cap_window(c,4.,True,[],lambda **kw:None)(cortical_learning=True,extra_windows=1)
    def test_refuse_wrong_learning_mode(self):
        c,p=self.make()
        with self.assertRaises(RuntimeError):cap_window(c,4.,True,[],lambda **kw:None)(cortical_learning=False,extra_windows=0)
    def test_exact_driver_seam(self):self.assertTrue(callable(driver()))
if __name__=="__main__":unittest.main()

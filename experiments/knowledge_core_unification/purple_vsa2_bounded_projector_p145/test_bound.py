import unittest,torch
from experiments.knowledge_core_unification.purple_vsa2_bounded_projector_p145.bound import preview
from ziwago.cortex.spiking_language import _update_projector
class BoundTests(unittest.TestCase):
    def test_exact_native_direction_and_ema(self):
        w=torch.zeros(6,4);f=torch.tensor([.1,.2,-.3,.4,.5,-.6]);e=torch.tensor([.1,-.8,.2,.5]);state=torch.zeros(4)
        gain,nxt,norm,scale=preview(w,f,e,.1,state,.99,1e-4)
        self.assertLess(scale,1.)
        self.assertEqual(torch.count_nonzero(state),0)
        raw,applied=_update_projector(w,f,e,gain,optimizer="rmsprop",rms_state=state,rms_decay=.99,rms_eps=1e-4)
        self.assertTrue(torch.equal(state,nxt))
        self.assertLessEqual(raw,norm+1e-6)
        brute=torch.outer(f,e/(nxt.sqrt()+1e-4))*gain
        torch.testing.assert_close(w,brute)
        self.assertAlmostEqual(raw,applied,places=5)
    def test_invalid_controls(self):
        with self.assertRaises(ValueError):preview(torch.zeros(2,2),torch.ones(2),torch.ones(2),.1,None,.99,1e-4)

"""Small algebraic checks for the one-coordinate intervention, not native evidence."""
import unittest
import torch
from owner_weight_factorial import expected_hybrid,delta_inventory,PATH
from ziwago.organism.trainer_handoff import data_sha256
from local_margin_credit import CreditPolicy
class FactorialMath(unittest.TestCase):
 def test_hybrid_exact_one_coordinate(self):
    a={'core':{'x':torch.tensor([1.])},'spiking_language_loop':{'w_projector':torch.tensor([[2.,3.]]),'bias':torch.tensor([4.])}}
    b={'core':{'x':torch.tensor([5.])},'spiking_language_loop':{'w_projector':torch.tensor([[6.,7.]]),'bias':torch.tensor([8.])}}
    expected={'core':a['core'],'spiking_language_loop':{'w_projector':b['spiking_language_loop']['w_projector'],'bias':a['spiking_language_loop']['bias']}}
    before=data_sha256(a);other=data_sha256(a,omit_paths=[PATH])
    self.assertEqual(expected_hybrid(a,b),data_sha256(expected))
    self.assertEqual(data_sha256(expected,omit_paths=[PATH]),other)
    self.assertEqual(data_sha256(a),before)
 def test_delta_inventory(self):
    a={'core':{'x':torch.tensor([1.]),'y':1},'rng':1}
    b={'core':{'x':torch.tensor([2.]),'y':1},'rng':2}
    d=delta_inventory(a,b);self.assertEqual(d['count'],2);self.assertEqual(set(d['changed']),{'core/x','rng'})
 def test_zero_explicit_only(self):
    self.assertEqual(CreditPolicy('diagnostic_zero',dose=0).dose,0.)
    for m,d in [('waterfill',0),('diagnostic_zero',1),('diagnostic_zero',.5),('stock',0)]:
     with self.assertRaises(ValueError):CreditPolicy(m,dose=d)
if __name__=='__main__':unittest.main()

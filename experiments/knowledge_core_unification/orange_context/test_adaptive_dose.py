"""Contract checks for the optional bounded coefficient dose."""
import math,unittest
import torch
from local_margin_credit import CreditPolicy,waterfill
class DoseTests(unittest.TestCase):
 def test_default_and_fixed_doses(self):
    self.assertEqual(CreditPolicy('waterfill').dose,1.)
    self.assertEqual(CreditPolicy('waterfill',dose=.5).dose,.5)
    self.assertEqual(CreditPolicy('waterfill',dose=.25).dose,.25)
 def test_invalid_dose(self):
    for d in (0,-1.,1.01,float('nan'),float('inf'),True,'0.5'):
     with self.assertRaises(ValueError):CreditPolicy('waterfill',dose=d)
 def test_no_other_policy_dose(self):
    for m in ('stock','guarded_waterfill'):
     with self.assertRaises(ValueError):CreditPolicy(m,dose=.5)
 def test_actual_coefficient_geometry(self):
    s=torch.tensor([.1,.4,.2,.3],dtype=torch.float32)
    h,c=waterfill(s,0,1.3,.25)
    for d in (.5,.25):
     z=h*d
     self.assertAlmostEqual(float(z.norm()),float(h.norm())*d,places=12)
     self.assertLessEqual(float(z.norm()),c['stock_budget']*d+1e-12)
     self.assertAlmostEqual(float(z[0]),c['target_coeff']*d,places=12)
if __name__=='__main__':unittest.main()

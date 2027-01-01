import unittest,torch
from cross import decomposition,metrics,V,EOS,match
class Tests(unittest.TestCase):
    def test_exact_factor_addition(self):
        r=decomposition(1,2,3,7);self.assertEqual(r['W_symmetric']+r['read_symmetric'],6);self.assertEqual(r['interaction'],3)
    def test_no_EOS_self_margin(self):
        self.assertIsNone(decomposition(None,None,None,None));x=torch.zeros(V);x[EOS]=2.;x[7]=3.
        r=metrics(x,EOS,7);self.assertIsNone(r['EOS_margin']);self.assertEqual(r['global_margin'],-1.)
    def test_fixed_vs_dynamic_rival(self):
        x=torch.zeros(V);x[3]=3.;x[4]=2.;x[7]=7.;x[EOS]=4.
        r=metrics(x,3,4);self.assertEqual(r['global_rival'],7);self.assertEqual(r['fixed_early_rival_margin'],1.);self.assertEqual(r['global_margin'],-4.);self.assertEqual(r['EOS_margin'],-1.)
    def test_invalid_partial_inventory(self):
        with self.assertRaises(ValueError):match([])
if __name__=='__main__':unittest.main()

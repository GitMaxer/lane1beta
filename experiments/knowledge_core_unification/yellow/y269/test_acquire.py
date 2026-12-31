import unittest
from .benchmark import run
from .acquire import choose_bracket
from ..y266.test_gain import fixture

class AcquisitionTests(unittest.TestCase):
    def test_equal_budget_and_protected(self):
        for peak in (.25,.75):
            r=run(21619,256,peak)
            self.assertFalse(r['initial_qualified'])
            a=r['arms'][0];self.assertEqual(a['gain'],peak);self.assertTrue(a['qualified'])
            for v in r['arms']:
                self.assertEqual((v['source_fit'],v['source_val'],v['source_cal']),(64,48,96))
                self.assertTrue(v['protected_unchanged'] and v['theta_unchanged'])
    def test_stale(self):
        _,_,m,p,_,_=fixture(21621,256,.05);self.assertIn(choose_bracket(p),(.25,.75))
        m.revoke(m.active('ctx','gain1')[0].pin)
        with self.assertRaises(ValueError):choose_bracket(p)
if __name__=='__main__':unittest.main()

import unittest
from chart_growth import run
class TestGrowth(unittest.TestCase):
    def test_append_preserves_old_charts(self):
        for mode in ['additive','overlap','nonlinear']:
            result=run(2293,mode)
            for n,row in result.items():
                self.assertTrue(row['existing_anchor_bytes_exact'])
                self.assertTrue(row['existing_chart_bytes_exact'])
                self.assertEqual(row['old_route_changed'],0.)
                self.assertEqual(row['old_identity_top1'],result['0']['old_identity_top1'])
    def test_sample_threshold_is_real(self):
        result=run(2293,'additive')
        self.assertGreater(result['32']['new_identity_top1'],result['4']['new_identity_top1'])
        self.assertGreater(result['32']['new_identity_top1'],.9)
    def test_nonlinear_not_qualified(self):
        result=run(2293,'nonlinear')
        self.assertLess(result['48']['new_identity_top1'],.95)
        self.assertGreater(result['48']['unknown_false_accept'],.05)
if __name__=='__main__':unittest.main()

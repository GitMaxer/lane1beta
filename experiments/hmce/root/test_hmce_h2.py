import unittest,numpy as np
from hmce_h2 import *
class Tests(unittest.TestCase):
 def test_no_unknown_context(self):
  with self.assertRaises(ValueError):predict(np.zeros((1,64,64),np.float32),np.zeros((1,64),np.float32),np.array([-1]))
 def test_accounting_and_local_exact(self):
  r=evaluate(4801,'local');q=r['candidates'];self.assertEqual(q['block_global']['parameters'],512);self.assertEqual(q['adaptive_global']['parameters'],1024);self.assertEqual(q['dense_context']['parameters'],12288);self.assertTrue(all(v['nonedge_exact_zero'] for v in q.values()));self.assertEqual(r['selected_on_cal'],'block_global')
 def test_sparse_vs_random_control(self):
  r=evaluate(4801,'sparse_context');a=r['candidates']['adaptive_context'];b=r['candidates']['random_context'];self.assertEqual(a['parameters'],b['parameters']);self.assertEqual(a['truth_edge_hits'],24);self.assertLess(a['test']['rmse'],b['test']['rmse']);self.assertEqual(r['selected_on_cal'],'adaptive_context')
 def test_random_abstains(self):self.assertIsNone(evaluate(4801,'random')['selected_on_cal'])
if __name__=='__main__':unittest.main()

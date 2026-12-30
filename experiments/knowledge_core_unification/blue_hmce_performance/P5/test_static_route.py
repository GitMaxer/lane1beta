import unittest
from static_route import rank2,compare
from test_audit_acute import fixture,execute
from audit_acute import summarize
class TestStatic(unittest.TestCase):
 def test_exact_rank_margin_and_tie(self):
  self.assertEqual(rank2([2.,1.,0.,-1.]),({0,1},1.))
  self.assertEqual(rank2([2.,1.,1.,-1.]),(None,0.))
 def test_fixture_route_ranks_are_descriptive(self):
  d=summarize(execute(fixture()));r=compare(d)
  self.assertEqual(r['per_arm']['stock']['prep/conditional_Rx']['frames'],4)
  self.assertEqual(r['static_source_pair_vs_actual_prefill']['null_adaptive']['Rq']['same_static_rank'],2)
  self.assertEqual(r['static_source_pair_vs_actual_prefill']['null_adaptive']['Rq']['same_actual_prefill'],2)
if __name__=='__main__':unittest.main(verbosity=2)

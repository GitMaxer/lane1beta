import unittest
from priority_peeling import priority_peel
from ranked_peeling import ranked_peel
from versioned_bundle import VersionedBundle
from sparse_block_bundle import SparseBlockBundle
from benchmark_shard import make_key
class PriorityTests(unittest.TestCase):
 def test_all_parity_priority_verified(self):
  for s in(VersionedBundle(42,128,32),SparseBlockBundle(42,8,32,32)):
   truth={make_key(i):i%32 for i in range(100)}
   for k,p in truth.items():s.insert(k,0,p)
   a=priority_peel(s,'all');b=ranked_peel(s,'fresh1');self.assertEqual(a['verified'],b['verified']);self.assertEqual(a['proof_tests'],b['proof_tests'])
   z=priority_peel(s,'priority');self.assertTrue(all(truth[k]==p for k,p in z['verified'].items()));self.assertLessEqual(z['proof_tests'],8*len(truth))
if __name__=='__main__':unittest.main()

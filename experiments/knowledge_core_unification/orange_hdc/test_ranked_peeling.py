import unittest,numpy as np
from ranked_peeling import ranked_peel,MODES
from versioned_bundle import VersionedBundle,Entry,commitment
from sparse_block_bundle import SparseBlockBundle
from benchmark_shard import make_key
class RankedTests(unittest.TestCase):
 def test_no_false_verification(self):
  for s in(VersionedBundle(35,128,32),SparseBlockBundle(35,8,32,32)):
   truth={make_key(i):i%32 for i in range(82)}
   for k,p in truth.items():s.insert(k,0,p)
   k=make_key(8);old=s.directory[k];s.directory[k]=Entry(old.revision,'f'*64,old.shard)
   for mode in MODES:
    z=ranked_peel(s,mode);self.assertNotIn(k,z['verified']);self.assertTrue(all(truth[k]==p for k,p in z['verified'].items()));self.assertLessEqual(z['proof_tests'],8*len(truth));self.assertLessEqual(z['max_per_key'],8)
if __name__=='__main__':unittest.main()

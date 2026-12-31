import unittest,numpy as np
from batch_peeling import peel_batch,score_batch
from verified_peeling import peel
from versioned_bundle import VersionedBundle
from sparse_block_bundle import SparseBlockBundle
from benchmark_shard import make_key
class BatchTests(unittest.TestCase):
 def test_exact(self):
  for s in (VersionedBundle(42,512,32,shards=2),SparseBlockBundle(42,16,64,32,shards=2)):
   for i in range(111):s.insert(make_key(i),0,i%32)
   s.replace(make_key(2),0,2,1,7);s.retract(make_key(5),0,5,1)
   for j,q in enumerate(s.bundles):
    r=q.astype(np.int32)-2;ks=[s._query_code(make_key(i))for i in range(64)];p=score_batch(s,r,ks)
    self.assertTrue(np.array_equal(p,np.stack([s._score_code(r,k)for k in ks])))
   expected=peel(s)
   for n in (1,7,64):self.assertEqual(peel_batch(s,chunk=n),expected)
if __name__=='__main__':unittest.main()

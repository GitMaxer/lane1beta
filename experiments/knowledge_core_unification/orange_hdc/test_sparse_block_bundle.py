import unittest,numpy as np
from sparse_block_bundle import SparseBlockBundle,bind,unbind
from versioned_bundle import Key
from verified_peeling import peel,exhaustive
class SparseTests(unittest.TestCase):
 def setUp(self):self.m=SparseBlockBundle(912,16,64,32,1,'balanced',4,True)
 def test_inverse_native_parity(self):
    from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
    native=SBCVSAShardedHippocampus(n_shards=1,n_blocks=16,block_len=64,shard_capacity=4,n_lsh_buckets=16,seed=3)
    rng=np.random.default_rng(16)
    for _ in range(64):
      a=rng.integers(0,64,16);b=rng.integers(0,64,16);z=bind(a,b,64)
      self.assertEqual(tuple(z),native.bind(tuple(a),tuple(b)))
      np.testing.assert_array_equal(unbind(z,b,64),a)
      self.assertEqual(tuple(a),native.unbind(tuple(z),tuple(b)))
 def test_version_retract(self):
    m=self.m;k=Key('id','giver','north','rel','s');m.insert(k,0,4);self.assertEqual(m.query(k,0)['candidate'],4)
    m.replace(k,0,4,1,7);self.assertEqual(m.query(k,1)['candidate'],7)
    m.retract(k,1,7,2);self.assertFalse(m.bundles[0].any())
 def test_lifecycle_and_peel(self):
    m=self.m;truth={}
    for i in range(24):k=Key(str(i),'giver','north','r','s'+str(i));m.insert(k,0,i);truth[k]=i
    self.assertEqual(m.book.dtype,np.uint8);self.assertEqual(m.bundles[0].dtype,np.uint16);self.assertEqual(exhaustive(m),truth)
    z=peel(m);self.assertEqual(z['verified'],truth)
    self.assertTrue(all(r['residual_nonzero']==0 for r in z['reports']))
 def test_underflow(self):
    m=self.m;k=Key('id','giver','north','rel','s');m.insert(k,0,4);m.bundles[0][:]=0
    with self.assertRaises(ValueError):m.retract(k,0,4,1)
    self.assertIn(k,m.directory)
if __name__=='__main__':unittest.main()

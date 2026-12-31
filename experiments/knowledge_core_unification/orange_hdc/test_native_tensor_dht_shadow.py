import unittest
import numpy as np
from native_tensor_dht_shadow import TensorDHTShadow
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
class Shadow(unittest.TestCase):
 def test_exact_rerank_and_stale(self):
  h=SBCVSAShardedHippocampus(shard_capacity=16,seed=8);r=np.random.default_rng(9);q=[]
  for _ in range(18):
   x=tuple(tuple(map(int,z))for z in r.integers(0,64,(4,16)));q.append(x);h.store_composite_episode(list(x),.5)
  s=TensorDHTShadow(h,713,32)
  try:
   z=s.query(h,(q[-1],),limit=16);self.assertEqual(z[0][1],s.window.query(h,(q[-1],),mode='bitmap').rows[0]);self.assertEqual(len(z[0][0]),16)
   h.store_composite_episode(list(q[0]),.25)
   with self.assertRaises(ValueError):s.query(h,(q[-1],))
  finally:s.close()

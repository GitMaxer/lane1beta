import unittest
import numpy as np
from qualified_dht_retention import QualifiedRetention
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
class Retention(unittest.TestCase):
 def test_flood(self):
  h=SBCVSAShardedHippocampus(shard_capacity=8,seed=8);s=QualifiedRetention(h,recent=2,unqualified_cap=2);r=np.random.default_rng(4)
  def q():return [tuple(map(int,x))for x in r.integers(0,64,(4,16))]
  for i in range(8):s.store(q(),.5,i,True)
  original=set(h.episodes_vsa)
  for i in range(8):self.assertIsNone(s.store(q(),.5,100+i,False))
  self.assertEqual(set(h.episodes_vsa),original);self.assertEqual(s.verify()['refusals'],8)
  for i in range(8):s.store(q(),.5,7,True)
  for i in range(10):s.store(q(),.5,100+i,False)
  self.assertEqual(s.verify()['unqualified'],1)
  h2=SBCVSAShardedHippocampus(shard_capacity=8,seed=8);s2=QualifiedRetention(h2,recent=2,unqualified_cap=2)
  for i in range(8):s2.store(q(),.5,7,True)
  for i in range(10):s2.store(q(),.5,100+i,False)
  self.assertEqual(s2.verify()['unqualified'],2)

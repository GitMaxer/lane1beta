import unittest
import numpy as np
from stratified_dht_retention import Retention,MODES
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
class Stratified(unittest.TestCase):
 def test_actual_native_eviction(self):
  r=np.random.default_rng(4);out={}
  for mode in MODES:
   h=SBCVSAShardedHippocampus(shard_capacity=8,seed=3);s=Retention(h,mode,1)
   for i in range(24):s.store([tuple(map(int,x))for x in r.integers(0,64,(4,16))],.1 if i%2 else .8,i if i<4 else 4)
   q=s.verify();self.assertEqual(q['residents'],8);self.assertEqual(q['evictions'],16);out[mode]=q['groups']
  self.assertEqual(out['fifo'],1);self.assertEqual(out['stratified'],5)

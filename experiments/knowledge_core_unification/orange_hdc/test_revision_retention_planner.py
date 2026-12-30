import unittest
import numpy as np
from revision_retention_planner import RevisionRetention
from hmce_retention_qualification import CurrentHMCEGroups
from native_dht_window import NativeDHTWindow,canonical
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
class Revision(unittest.TestCase):
 def test_demote_without_erasure(self):
  a=CurrentHMCEGroups('rev',('a','b','c'));h=SBCVSAShardedHippocampus(shard_capacity=4,seed=8);p=RevisionRetention(h,a,recent=1,unqualified_cap=1);r=np.random.default_rng(1)
  def q():return [tuple(map(int,x))for x in r.integers(0,64,(4,16))]
  try:
   x=a.observe('s',0,'a',b'entity[x] name[A] giver');y=a.observe('t',0,'b',b'entity[x] name[B] receiver');qx=q();i=p.store(qx,.8,a.qualify(x));j=p.store(q(),.8,a.qualify(y));p.store(q(),.1,None);z=a.observe('r',0,'a',b'entity[y] name[C] giver');v=a.observe('u',0,'b',b'entity[y] name[C] receiver');p.store(q(),.5,a.qualify(v));w=NativeDHTWindow(h,validator='vectorized');before=canonical(h)[0];a.revoke(x);self.assertEqual(p.refresh(),(i,j));self.assertEqual(canonical(h)[0],before);self.assertEqual(p.verify()['stale_historical'],2);self.assertTrue(w.query(h,(tuple(qx),)).rows[0]);p.store(q(),.2,a.qualify(v));self.assertNotIn(i,h.episodes_vsa);self.assertIn(j,h.episodes_vsa)
   with self.assertRaises(ValueError):w.query(h,(tuple(qx),))
   w.close()
  finally:a.close()

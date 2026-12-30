import os,unittest
import numpy as np
from hadamard_pointer import WalshBook,FastWalsh
from sharded_walsh_memory import ShardedWalsh,conservative_capacity
@unittest.skipUnless(os.environ.get('ORANGE_WALSH_BINARY'),'compiled Walsh kernel required')
class Shards(unittest.TestCase):
 def test_lifecycle_and_admission(self):
  b=WalshBook(5,512,128);f=FastWalsh(os.environ['ORANGE_WALSH_BINARY']);s=ShardedWalsh(b,f,4,'two',1);self.assertGreater(conservative_capacity(b),1);accepted=[]
  for i in range(32):
   x=(1,i);before=s.counters.copy();load=s.loads.copy();ok=s.insert(x,0,i)
   if ok:accepted.append((x,i))
   else:np.testing.assert_array_equal(before,s.counters);np.testing.assert_array_equal(load,s.loads)
  self.assertEqual(len(accepted),4);self.assertTrue(np.all(s.loads==1));x,v=accepted[0];self.assertEqual(s.query(x,0),(v,True,False));s.replace(x,0,v,1,77);self.assertEqual(s.query(x,1),(77,True,False));self.assertEqual(s.query(x,0),(None,False,None));s.retract(x,1,77,2);self.assertEqual(s.query(x,2),(None,False,None));self.assertTrue(s.insert(x,3,21));self.assertEqual(s.query(x,3),(21,True,False))
  with self.assertRaises(ValueError):s.replace(x,0,v,4,99)

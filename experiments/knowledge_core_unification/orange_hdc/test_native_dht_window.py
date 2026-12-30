import unittest,threading,copy,random
from native_dht_window import NativeDHTWindow
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
class NativeWindowTests(unittest.TestCase):
 def fixture(self):
  h=SBCVSAShardedHippocampus(shard_capacity=9,seed=5);r=random.Random(22)
  for i in range(12):h.store_composite_episode([tuple(r.randrange(64)for _ in range(16))for _ in range(i%4+1)],.5)
  q=tuple(tuple(r.randrange(64)for _ in range(16))for _ in range(4));return h,q
 def test_freshness(self):
  h,q=self.fixture();w=NativeDHTWindow(h);a=w.query(h,(q,q),5);b=w.query(h,(q,q),mode='scan');self.assertEqual(a.rows,b.rows);self.assertEqual(a.receipts,b.receipts);self.assertFalse(a.execution_permitted)
  other=copy.deepcopy(h)
  with self.assertRaises(ValueError):w.query(other,(q,))
  errors=[]
  def f():
   try:w.query(h,(q,))
   except ValueError:errors.append(True)
  t=threading.Thread(target=f);t.start();t.join();self.assertEqual(errors,[True])
  h.store_composite_episode(list(q),.5)
  with self.assertRaises(ValueError):w.query(h,(q,))
  with self.assertRaises(ValueError):w.query(h,(q,))
  fresh=NativeDHTWindow(h);self.assertNotEqual(fresh.source_sha,w.source_sha);fresh.close()
  with self.assertRaises(ValueError):fresh.query(h,(q,))
 def test_corruption(self):
  for mode in ('salience','source','binding','allocator','role'):
   h,q=self.fixture();w=NativeDHTWindow(h);i=min(h.episodes_vsa)
   if mode=='salience':h.episodes_vsa[i]=(h.episodes_vsa[i][0],.25)
   elif mode=='source':h.episode_slot_codes.pop(i)
   elif mode=='binding':h.episodes_vsa[i]=(tuple(reversed(h.episodes_vsa[i][0])),.5)
   elif mode=='allocator':h.next_ep_id=i
   else:h.role_codes[0]=tuple((n+1)%64 for n in h.role_codes[0])
   with self.assertRaises(ValueError):w.query(h,(q,))
 def test_vectorized_gate(self):
  h,q=self.fixture();base=NativeDHTWindow(h);fast=NativeDHTWindow(h,validator="vectorized");self.assertEqual(base.query(h,(q,)).receipts,fast.query(h,(q,)).receipts)
  with self.assertRaises(ValueError):fast.query(copy.deepcopy(h),(q,))
  h.store_composite_episode(list(q),.5)
  with self.assertRaises(ValueError):fast.query(h,(q,))
 def test_graph_outside_scope(self):
  h,q=self.fixture();w=NativeDHTWindow(h);a=w.query(h,(q,));keys=list(h.episodes_vsa);h.link_episodes(keys[0],keys[-1],weight=.99);b=w.query(h,(q,));self.assertEqual(a.receipts,b.receipts)
  with self.assertRaises(ValueError):w.query(h,((q[0],),))
if __name__=='__main__':unittest.main()

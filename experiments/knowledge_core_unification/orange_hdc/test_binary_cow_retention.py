import unittest,copy
import numpy as np
from transactional_retention import full_pin
from cow_retention import CopyOnWriteRetention
from binary_cow_retention import BinaryCowRetention
from binary_dht_pin import binary_pin
from hmce_retention_qualification import CurrentHMCEGroups
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
class Test(unittest.TestCase):
 def test_exact_native_and_owner_binding(self):
  hs=[SBCVSAShardedHippocampus(shard_capacity=16,seed=8)for _ in range(2)];qs=[CurrentHMCEGroups('binary-cow',('a','b','c'))for _ in range(2)];ps=[CopyOnWriteRetention(hs[0],qs[0],2,2),BinaryCowRetention(hs[1],qs[1],2,2)];rng=np.random.default_rng(42);pp=[]
  try:
   for q in qs:q.observe('a',0,'a',b'entity[x] name[A] giver');pp.append(q.qualify(q.observe('b',0,'b',b'entity[x] name[B] receiver')))
   for i in range(40):
    z=[tuple(map(int,x))for x in rng.integers(0,64,(4,16))];ids=[p.store(z,.6,pp[j]if i%5 else None)for j,p in enumerate(ps)];self.assertEqual(ids[0],ids[1]);self.assertEqual(full_pin(hs[0]),full_pin(hs[1]));self.assertEqual(ps[0].groups,ps[1].groups)
   p=ps[1];h=hs[1];before=p.verify();self.assertEqual(before['pin'],binary_pin(h));root=h.__dict__
   for inj in('after_evict','mid_store','after_insert','before_commit','after_owner_swap'):
    with self.assertRaises((ValueError,TypeError,AttributeError)):p.store(z,.8,pp[1],inject=inj)
    self.assertIs(h.__dict__,root);self.assertEqual(p.verify(),before)
   other=copy.deepcopy(h);p.owner=other
   with self.assertRaises(ValueError):p.store(z,.8,None)
   self.assertEqual(binary_pin(other),before['pin']);p.owner=h;self.assertEqual(p.verify(),before)
  finally:
   for p in ps:p.close()
   for q in qs:q.close()

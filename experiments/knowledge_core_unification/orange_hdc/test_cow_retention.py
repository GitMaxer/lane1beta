import unittest
import numpy as np
from transactional_retention import TransactionalRetention,full_pin,validate
from cow_retention import CopyOnWriteRetention,stage_cow
from hmce_retention_qualification import CurrentHMCEGroups
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
class COW(unittest.TestCase):
 def test_exact_native_and_readonly_guard(self):
  a=CurrentHMCEGroups('cow',('a','b','c'));b=CurrentHMCEGroups('cow',('a','b','c'));hs=[SBCVSAShardedHippocampus(shard_capacity=16,seed=8)for _ in range(2)];ps=[TransactionalRetention(hs[0],a,2,2),CopyOnWriteRetention(hs[1],b,2,2)];r=np.random.default_rng(42);perm=[[],[]]
  try:
   for i,z in enumerate((a,b)):
    for g in range(3):
     z.observe(f'a{g}',0,'a',f'entity[T{g}] name[N{g}] giver'.encode());x=z.observe(f'b{g}',0,'b',f'entity[T{g}] name[C{g}] receiver'.encode());perm[i].append(z.qualify(x))
   for j in range(40):
    z=[tuple(map(int,x))for x in r.integers(0,64,(4,16))];ids=[p.store(z,.5,perm[i][j%3]if j%5 else None)for i,p in enumerate(ps)];self.assertEqual(ids[0],ids[1]);self.assertEqual(full_pin(hs[0]),full_pin(hs[1]));self.assertEqual(ps[0].groups,ps[1].groups)
   h=hs[1];p=ps[1];before=p.verify();root=h.__dict__
   for inject in('after_evict','mid_store','after_insert','before_commit','after_owner_swap'):
    with self.assertRaises((ValueError,TypeError,AttributeError)):p.store(z,.7,perm[1][0],inject=inject)
    self.assertEqual(p.verify(),before);self.assertIs(h.__dict__,root)
   # Direct unexpected mutation through untouched native concept proxy fails before live owner mutation.
   stage,fin=stage_cow(h,z,None,None)
   with self.assertRaises(TypeError):stage.concept_adj['unexpected']={}
   self.assertEqual(p.verify(),before)
  finally:
   for p in ps:p.close()
   a.close();b.close()

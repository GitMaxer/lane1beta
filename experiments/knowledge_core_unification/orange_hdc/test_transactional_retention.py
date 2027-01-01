import unittest,threading,asyncio,copy
import numpy as np
from transactional_retention import TransactionalRetention,full_pin
from hmce_retention_qualification import CurrentHMCEGroups
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
class Tx(unittest.TestCase):
 def test_exact_native_failure_and_foreign(self):
  a=CurrentHMCEGroups('tx',('a','b','c'));h=SBCVSAShardedHippocampus(shard_capacity=4,seed=8);p=TransactionalRetention(h,a,1,1);r=np.random.default_rng(42)
  def q():return [tuple(map(int,x))for x in r.integers(0,64,(4,16))]
  try:
   x=a.observe('x',0,'a',b'entity[x] name[A] giver');y=a.observe('y',0,'b',b'entity[x] name[B] receiver');permit=a.qualify(y)
   for _ in range(3):p.store(q(),.7,permit)
   p.store(q(),.1,None);before=p.verify();root=h.__dict__;refs={k:id(v)for k,v in root.items()};code=q()
   for point in('after_evict','mid_store','after_insert','before_commit','after_owner_swap'):
    with self.assertRaises(ValueError):p.store(code,.9,permit,inject=point)
    self.assertEqual(p.verify(),before);self.assertIs(h.__dict__,root);self.assertEqual({k:id(v)for k,v in vars(h).items()},refs)
   errs=[]
   def foreign():
    try:p.store(code,.8,None)
    except ValueError:errs.append(True)
   t=threading.Thread(target=foreign);t.start();t.join();self.assertEqual(errs,[True]);self.assertEqual(p.verify(),before)
   async def task():
    with self.assertRaises(ValueError):p.store(code,.8,None)
   asyncio.run(task());self.assertEqual(p.verify(),before)
   foreign_owner=copy.deepcopy(h);p.owner=foreign_owner
   with self.assertRaises(ValueError):p.store(code,.8,None)
   self.assertEqual(full_pin(foreign_owner),before['pin']);p.owner=h;self.assertEqual(p.verify(),before)
   i=p.store(code,.9,permit);self.assertIn(i,h.episodes_vsa);a.revoke(x);native=full_pin(h);self.assertTrue(p.refresh());self.assertEqual(native,full_pin(h));before=p.verify()
   with self.assertRaises(ValueError):p.store(q(),.9,permit)
   self.assertEqual(p.verify(),before)
   h.gamma_tick_counter+=1
   with self.assertRaises(ValueError):p.store(q(),.8,None)
   p.close()
  finally:a.close()

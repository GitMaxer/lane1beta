import os,unittest
import numpy as np
from hadamard_pointer import WalshBook,FastWalsh
from sharded_walsh_memory import ShardedWalsh
from shard_rebalance import propose,apply,state_pin
@unittest.skipUnless(os.environ.get('ORANGE_WALSH_BINARY'),'compiled Walsh kernel required')
class Rebalance(unittest.TestCase):
 def test_atomic_current_source_and_foreign(self):
  b=WalshBook(5,512,256);f=FastWalsh(os.environ['ORANGE_WALSH_BINARY']);s=ShardedWalsh(b,f,8,'first');vals={}
  # same first bucket, varied alternate
  for i in range(1000):
   x=(1,i)
   if s._choices(x)[0]!=0:continue
   v=i%256;s.insert(x,0,v);vals[x]=(0,v)
   if len(vals)==24:break
  plan=propose(s);self.assertGreater(len(plan.moves),0);proof={m.path:vals[m.path]for m in plan.moves};old=state_pin(s)
  q=dict(proof);q.pop(next(iter(q)))
  with self.assertRaises(ValueError):apply(s,plan,q)
  self.assertEqual(old,state_pin(s));q=dict(proof);x=next(iter(q));q[x]=(0,(q[x][1]+1)%256)
  with self.assertRaises(ValueError):apply(s,plan,q)
  with self.assertRaises(ValueError):apply(s,plan,proof,fail_before_publish=True)
  self.assertEqual(old,state_pin(s));other=ShardedWalsh(b,f,8,'first')
  with self.assertRaises(ValueError):apply(other,plan,proof)
  result=apply(s,plan,proof);self.assertLess(result['new_max'],result['old_max']);expect=np.zeros_like(s.counters,dtype=np.int32)
  for x,e in s.directory.items():expect[e.shard]+=s._bind(x,vals[x][1])
  np.testing.assert_array_equal(expect,s.counters)
  with self.assertRaises(ValueError):apply(s,plan,proof)
  p=propose(s);x=next(iter(vals));s.replace(x,0,vals[x][1],1,(vals[x][1]+1)%256);new=state_pin(s)
  with self.assertRaises(ValueError):apply(s,p,{m.path:vals[m.path]for m in p.moves})
  self.assertEqual(new,state_pin(s))

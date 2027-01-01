import unittest,copy
import numpy as np
from binary_dht_pin import binary_pin
from transactional_retention import full_pin
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
class Test(unittest.TestCase):
 def test_valid_same_and_differences(self):
  h=SBCVSAShardedHippocampus(shard_capacity=16,seed=8);r=np.random.default_rng(42)
  for i in range(8):h.store_composite_episode([tuple(map(int,c))for c in r.integers(0,64,(4,16))],salience=float(i)/10,concepts=['a','b'])
  a=binary_pin(h);b=full_pin(h);q=copy.deepcopy(h);self.assertEqual(a,binary_pin(q));self.assertEqual(b,full_pin(q));
  def checks(fn):
   q=copy.deepcopy(h);fn(q);self.assertNotEqual(b,full_pin(q));self.assertNotEqual(a,binary_pin(q))
  checks(lambda q:setattr(q,'gamma_tick_counter',1));checks(lambda q:setattr(q,'next_ep_id',q.next_ep_id+1));checks(lambda q:q.episodes_vsa.__setitem__(0,(q.episodes_vsa[0][0],-0.0)));checks(lambda q:q.concept_to_episodes['a'].reverse());checks(lambda q:q.episode_to_concepts[0].reverse());checks(lambda q:q.ppr_adj[0].__setitem__(1,.8));checks(lambda q:setattr(q,'episodes_vsa',dict(reversed(list(q.episodes_vsa.items())))));checks(lambda q:setattr(q,'_ppr_incoming',None));checks(lambda q:setattr(q,'_last_stored_ep_id',None));q=copy.deepcopy(h);q.role_codes[0]=tuple([True]+list(q.role_codes[0][1:]));
  with self.assertRaises(ValueError):binary_pin(q)

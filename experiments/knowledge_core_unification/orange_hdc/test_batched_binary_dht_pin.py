import copy,unittest
import numpy as np
from binary_dht_pin import binary_pin
from batched_binary_dht_pin import batched_pin
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

class Batched(unittest.TestCase):
    def test_exact_v2_and_malformed(self):
        for seed in(1101,1103):
            h=SBCVSAShardedHippocampus(shard_capacity=16,seed=seed);r=np.random.default_rng(seed)
            for i in range(32):
                h.store_composite_episode([tuple(map(int,c))for c in r.integers(0,64,(4,16))],salience=float(i)/10,concepts=['a','b'+str(i%3)])
                self.assertEqual(binary_pin(h),batched_pin(h))
            eid=next(iter(h.episodes_vsa))
            for fn in (lambda q:setattr(q,'gamma_tick_counter',1),lambda q:q.episodes_vsa.__setitem__(eid,(q.episodes_vsa[eid][0],-0.0)),
                       lambda q:q.concept_to_episodes['a'].reverse(),lambda q:setattr(q,'episodes_vsa',dict(reversed(list(q.episodes_vsa.items())))),
                       lambda q:setattr(q,'_ppr_incoming',None),lambda q:setattr(q,'_last_stored_ep_id',None)):
                q=copy.deepcopy(h);fn(q);self.assertEqual(binary_pin(q),batched_pin(q))
            for fn in (lambda q:setattr(q,'gamma_tick_counter',True),lambda q:setattr(q,'next_ep_id',-1),
                       lambda q:q.episodes_vsa.__setitem__(eid,(q.episodes_vsa[eid][0],1)),
                       lambda q:q.episodes_vsa.__setitem__(eid,(q.episodes_vsa[eid][0],float('nan'))),
                       lambda q:q.role_codes.__setitem__(0,tuple([True]+list(q.role_codes[0][1:])))):
                q=copy.deepcopy(h);fn(q)
                for f in(binary_pin,batched_pin):
                    with self.assertRaises(ValueError):f(q)

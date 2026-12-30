import unittest,random,copy
from canonical_vectorized import canonical_vectorized,canonical
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
class CanonicalTests(unittest.TestCase):
 def fixture(self,w=64,b=16,s=4):
  h=SBCVSAShardedHippocampus(n_shards=s,n_blocks=b,block_len=w,shard_capacity=17);r=random.Random(22)
  for i in range(25):h.store_composite_episode([tuple(r.randrange(w)for _ in range(b))for _ in range(i%5+1)], r.random())
  return h
 def test_exact(self):
  for w,b,s in((1,8,1),(7,9,2),(64,16,4),(256,32,4)):
   h=self.fixture(w,b,s);self.assertEqual(canonical(h),canonical_vectorized(h))
 def test_malformed(self):
  for mode in ('bool','missing','role','bound','salience','allocator'):
   h=self.fixture();i=min(h.episodes_vsa)
   if mode=='bool':
    z=list(h.episode_slot_codes[i]);c=list(z[0]);c[0]=True;z[0]=tuple(c);h.episode_slot_codes[i]=tuple(z)
   elif mode=='missing':h.episode_slot_codes.pop(i)
   elif mode=='role':h.role_codes[0]=tuple((n+1)%64 for n in h.role_codes[0])
   elif mode=='bound':
    z=list(h.episodes_vsa[i][0]);c=list(z[0]);c[0]=(c[0]+1)%64;z[0]=tuple(c);h.episodes_vsa[i]=(tuple(z),h.episodes_vsa[i][1])
   elif mode=='salience':h.episodes_vsa[i]=(h.episodes_vsa[i][0],float('nan'))
   else:h.next_ep_id=i
   for fn in(canonical,canonical_vectorized):
    with self.assertRaises(ValueError):fn(h)
if __name__=='__main__':unittest.main()

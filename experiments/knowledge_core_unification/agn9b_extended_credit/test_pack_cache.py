import unittest,numpy as np
from pack_cache import PackCache,scoped_pack_cache
from receptor import Receiver,DIM,receiver_pack
class Cache(unittest.TestCase):
 def test_equal_input_and_invalidation(self):
  rng=np.random.default_rng(16);n=64;g=rng.uniform(1,2,n).astype('float32');a=rng.random((n,7));b=rng.normal(size=7);ff=rng.normal(size=(n,64));c=rng.normal(size=(7,64));w=rng.random(n);m=Receiver(rng.normal(size=(n,1))*.02,rng.normal(size=(DIM,1)));args=(g,a,b,ff,c,w,{'x':m});cache=PackCache(receiver_pack,2);x=cache(*args);y=cache(*args);self.assertEqual(cache.hits,1);self.assertEqual(cache.misses,1);np.testing.assert_equal(x[0]['x'],receiver_pack(*args)[0]['x']);np.testing.assert_equal(x[0]['x'],y[0]['x']);self.assertFalse(y[0]['x'].flags.writeable)
  w2=w.copy();w2[0]=np.nextafter(w2[0],1.);cache(g,a,b,ff,c,w2,{'x':m});self.assertEqual(cache.misses,2);cache(g,a,b,ff,c,w,{'x':Receiver.zero(n)});self.assertEqual(cache.misses,3);self.assertEqual(len(cache.cache),2)
 def test_scope(self):
  import receiver_adapter
  old=receiver_adapter.receiver_pack
  with scoped_pack_cache() as c:self.assertIs(receiver_adapter.receiver_pack,c)
  self.assertIs(receiver_adapter.receiver_pack,old);self.assertEqual(len(c.cache),0)
if __name__=='__main__':unittest.main()

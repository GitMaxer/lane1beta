import unittest,numpy as np
from addressed_sdm import AddressedSDM
from benchmark_shard import make_key
from versioned_bundle import code
class SDMTests(unittest.TestCase):
 def test_exact_lifecycle(self):
  s=AddressedSDM(42,d=512,locations=8,k=3,vocab=32);truth={make_key(i):i%32 for i in range(25)}
  for k,p in truth.items():s.insert(k,0,p)
  k=make_key(3);s.replace(k,0,3,1,7);truth[k]=7;z=make_key(4);s.retract(z,0,4,1);del truth[z]
  sums=[np.zeros(s.d,dtype=np.int64)for _ in s.banks]
  for k,p in truth.items():
   for j in s.directory[k].locations:sums[j]+=s._binding(k,p)
   r=s.query(k,s.directory[k].revision,s.address(k),code(s.seed,k,s.d));self.assertTrue(r['candidate'] is None or r['candidate']==p)
  self.assertTrue(all(np.array_equal(a,b)for a,b in zip(sums,s.banks)));self.assertEqual(s.query(z,0,s.address(z),code(s.seed,z,s.d))['status'],'unqualified')
  with self.assertRaises(ValueError):s.replace(make_key(3),0,3,2,2)
if __name__=='__main__':unittest.main()

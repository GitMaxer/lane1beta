import random,unittest
from bounded_resonator import commitment
from exact_factor_mih import build,query,exhaustive
class ExactFactor(unittest.TestCase):
 def test_radius_ambiguity_and_cap(self):
    rng=random.Random(187);b=[[rng.getrandbits(128)for _ in range(8)]for _ in range(4)];a=[tuple(range(8))]*4;ids=(1,3,5,7);q=0
    for book,i in zip(b,ids):q^=book[i]
    for r in(0,1,7,32):
      idx=build(128,b,a,r);z=q^sum(1<<j for j in rng.sample(range(128),r));out=query(idx,z,commitment(ids))
      self.assertEqual(out['matches'],exhaustive(idx,z));self.assertEqual(out['candidate'],ids)
      self.assertEqual(query(idx,z,'0'*64)['status'],'foreign_commitment')
      self.assertEqual(query(idx,z,None)['status'],'no_source_commitment')
      self.assertEqual(query(idx,z,commitment(ids),0)['status'],'budget_refused')
    with self.assertRaises(TypeError):idx.maps[0][0]=()
    b[0][2]=b[0][1];idx=build(128,b,a,0);out=query(idx,q,commitment(ids));self.assertEqual(out['status'],'ambiguous');self.assertEqual(len(out['matches']),2)
 def test_invalid(self):
    b=[[1,4]]*4;a=[(0,1)]*4
    with self.assertRaises(ValueError):build(32,b,a,32)
    with self.assertRaises(ValueError):build(32,b,a,5,max_entries=2)
    with self.assertRaises(ValueError):build(32,b,[(0,0)]*4,2)

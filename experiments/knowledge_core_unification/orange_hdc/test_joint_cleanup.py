import unittest,numpy as np
from benchmark_joint import codes
from joint_cleanup import bundle,decode,direct
class JointTests(unittest.TestCase):
 def setUp(self):
    g=np.random.default_rng(99);self.keys=codes(g,12,512);self.book=codes(g,32,512);self.values=g.integers(0,32,size=12,dtype=np.int64);self.b=bundle(self.keys,self.book,self.values)
 def test_inverse_single(self):
    k=self.keys[:1];v=self.values[:1];b=bundle(k,self.book,v);np.testing.assert_array_equal(decode(k,self.book,b)['decoded'],v)
 def test_monotonic_and_reconstruction(self):
    z=decode(self.keys,self.book,self.b);energies=[z['initial_energy']]+[r['energy']for r in z['sweeps']];self.assertTrue(all(x>=y for x,y in zip(energies,energies[1:])));np.testing.assert_array_equal(z['initial'],direct(self.keys,self.book,self.b))
 def test_ties_no_cycle(self):
    z=decode(self.keys,self.book,np.zeros_like(self.b));self.assertEqual(z['final_energy'],min([z['initial_energy']]+[q['energy']for q in z['sweeps']]))
 def test_duplicate_key_refused(self):
    k=self.keys.copy();k[1]=k[0]
    with self.assertRaises(ValueError):decode(k,self.book,self.b)
 def test_malformed_refused(self):
    with self.assertRaises(ValueError):decode(self.keys,self.book,self.b.astype(np.float32))
if __name__=='__main__':unittest.main()

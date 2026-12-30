import unittest,numpy as np
from versioned_bundle import VersionedBundle,Key
from verified_peeling import peel,exhaustive
class PeelingTests(unittest.TestCase):
 def setUp(self):
    self.s=VersionedBundle(19,512,64,2,'balanced');self.truth={}
    for i in range(80):
     k=Key(str(i),'giver','north','rel','s'+str(i));self.s.insert(k,0,i%64);self.truth[k]=i%64
 def test_readonly_and_exact(self):
    raw=[v.copy()for v in self.s.bundles];e=self.s.epoch
    z=peel(self.s);self.assertEqual(z['epoch'],e);self.assertEqual(exhaustive(self.s),self.truth)
    direct=sum(self.s.query(k,0)['status']=='verified'for k in self.truth)
    self.assertGreaterEqual(len(z['verified']),direct);self.assertTrue(all(self.truth[k]==p for k,p in z['verified'].items()))
    self.assertTrue(all(np.array_equal(a,b)for a,b in zip(raw,self.s.bundles)))
 def test_revisions(self):
    k=next(iter(self.truth));old=self.truth[k];new=(old+1)%64;self.s.replace(k,0,old,1,new);self.truth[k]=new
    z=peel(self.s);self.assertTrue(all(self.truth[k]==p for k,p in z['verified'].items()))
 def test_corrupted_residual(self):
    self.s.bundles[0][:]+=1
    z=peel(self.s);self.assertTrue(all(self.truth[k]==p for k,p in z['verified'].items()))
    self.assertGreater(z['reports'][0]['residual_nonzero'],0)
 def test_invalid_budget(self):
    with self.assertRaises(ValueError):peel(self.s,max_rounds=0)
if __name__=='__main__':unittest.main()

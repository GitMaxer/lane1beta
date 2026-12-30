import copy,unittest
import numpy as np
from versioned_bundle import VersionedBundle,Key,code
def key(i,role='giver',ctx='north'):return Key('item'+str(i),role,ctx,'rel','source'+str(i))
class VersionedTests(unittest.TestCase):
 def setUp(self):self.m=VersionedBundle(19,512,32,2,'balanced',2,False)
 def test_revision_and_retract(self):
    k=key(1);m=self.m;self.assertTrue(m.insert(k,0,3));r=m.query(k,0);self.assertEqual(r['candidate'],3);self.assertTrue(m.current_receipt(k,r))
    m.replace(k,0,3,1,7);self.assertEqual(m.query(k,1)['candidate'],7);self.assertEqual(m.query(k,0)['status'],'unqualified');self.assertFalse(m.current_receipt(k,r))
    m.retract(k,1,7,2);self.assertEqual(m.query(k,1)['status'],'unqualified');self.assertTrue(all(not np.any(q)for q in m.bundles))
    with self.assertRaises(ValueError):m.insert(k,2,3)
    self.assertTrue(m.insert(k,3,3))
 def test_wrong_old_proof_atomic(self):
    k=key(1);m=self.m;m.insert(k,0,3);q=[v.copy()for v in m.bundles];before=(dict(m.directory),m.epoch)
    with self.assertRaises(ValueError):m.replace(k,0,4,1,5)
    self.assertEqual((m.directory,m.epoch),before);self.assertTrue(all(np.array_equal(a,b)for a,b in zip(q,m.bundles)))
 def test_capacity(self):
    for i in range(4):self.assertTrue(self.m.insert(key(i),0,i))
    self.assertFalse(self.m.insert(key(4),0,4));self.assertEqual(self.m.loads,[2,2])
 def test_growth(self):
    m=VersionedBundle(2,512,32,1,'balanced',2,True)
    for i in range(7):self.assertTrue(m.insert(key(i),0,i))
    self.assertEqual(m.loads,[2,2,2,1])
 def test_cross_role_and_conflict(self):
    m=VersionedBundle(9,2048,32)
    k=Key('same','giver','north','rel','s1');j=Key('same','giver','north','rel','s2')
    m.insert(k,0,1);m.insert(j,0,2)
    self.assertEqual(m.resolve([(k,0),(j,0)])['status'],'conflict')
    self.assertEqual(m.query(Key('same','receiver','north','rel','s1'),0)['status'],'unqualified')
    with self.assertRaises(ValueError):m.resolve([(k,0),(Key('same','receiver','north','rel','s1'),0)])
 def test_counters_reconstruct_revisions(self):
    m=VersionedBundle(55,512,32,2,'balanced',10,True);truth={}
    for i in range(20):k=key(i);m.insert(k,0,i);truth[k]=i
    for i in range(0,20,2):k=key(i);m.replace(k,0,i,1,(i+3)%32);truth[k]=(i+3)%32
    for i in range(0,20,4):k=key(i);m.retract(k,1,truth.pop(k),2)
    exp=[np.zeros(m.d,dtype=np.int32)for _ in m.bundles]
    for k,v in truth.items():exp[m.directory[k].shard]+=code(m.seed,k,m.d)*m.book[v]
    self.assertTrue(all(np.array_equal(a,b)for a,b in zip(exp,m.bundles)))
 def test_no_clear_unverified_candidate(self):
    m=VersionedBundle(19,8,2,1);k=key(1);m.insert(k,0,0)
    # Deliberately corrupt candidate geometry, not authority directory.
    m.bundles[0]=m._binding(k,1).astype(np.int32)
    z=m.query(k,0);self.assertEqual(z['status'],'candidate_refused');self.assertIsNone(z['candidate']);self.assertNotIn('raw_candidate',z)
    self.assertFalse(m.current_receipt(k,z))
if __name__=='__main__':unittest.main()

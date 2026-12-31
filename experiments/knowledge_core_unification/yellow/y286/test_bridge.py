import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from .bridge import Bridge,qualified
class TestBridge(unittest.TestCase):
    def test_generation_and_revocation(self):
        w=world(13379,12);m=Memory.acquire(w.body,('sense',),width=256,seed=12)
        b=Bridge(m,'native-owner',np.eye(4),('g',),capacity=8)
        names=list(w.states);x=np.ones((2,4));y=x*.8
        keys=[(*HOME,'sense','agent',s,'patient') for s in names[:3]]
        for k in keys:
            p,pins=qualified(m,k);b.admit('g',k,0,p,pins,'fixture-physical',x,y,expected_root=b.roots()['g'])
        root=b.roots();plan=b.compile('g',.1);z=b.predict(x,plan)
        w.body.revoke(w.receipts[names[4]][0])
        with self.assertRaises(ValueError):b.predict(x,plan)
        m=m.refresh();r=b.refresh(m);self.assertEqual(r['revoked'],0);self.assertEqual(root,b.roots())
        with self.assertRaises(ValueError):b.predict(x,plan)
        plan=b.compile('g',.1);np.testing.assert_array_equal(b.predict(x,plan),z)
        old,pins=qualified(m,keys[0]);w.body.revoke(w.receipts[names[0]][0]);m=m.refresh();r=b.refresh(m)
        self.assertEqual(r['revoked'],1);self.assertEqual(r['preserved'],2)
        with self.assertRaises(ValueError):b.admit('g',keys[0],1,old,pins,'fixture-physical',x,y,expected_root=b.roots()['g'])
        self.assertNotEqual(root,b.roots())
    def test_owner_identity(self):
        a=world(3,12);b=world(3,12);ma=Memory.acquire(a.body,('sense',));mb=Memory.acquire(b.body,('sense',))
        g=Bridge(ma,'native',np.eye(2),('g',))
        with self.assertRaises(ValueError):g.refresh(mb)
if __name__=='__main__':unittest.main()

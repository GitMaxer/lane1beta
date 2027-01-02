import unittest
import numpy as np
from .region import SourcePin,Region
from .transport import Transport,compose,discrepancy,agreement

class TestTransport(unittest.TestCase):
    def setUp(self):
        self.r=np.array([[0.,-1.],[1.,0.]])
        self.versions={'A':'1','B':'2','C':'3'}
        self.a=Transport('s','c','x','y',self.r,[1,2],(SourcePin('A','1'),))
        self.b=Transport('s','c','y','z',self.r,[2,3],(SourcePin('B','2'),))

    def test_composition_order_and_inverse(self):
        x=np.array([[1.,2.],[3.,4.]])
        ab=compose([self.a,self.b]); ref=self.b.apply(self.a.apply(x,versions=self.versions),versions=self.versions)
        np.testing.assert_array_equal(ab.apply(x,versions=self.versions),ref)
        np.testing.assert_array_equal(ab.inverse().apply(ref,versions=self.versions),x)
        self.assertEqual(len(ab.pins),2)
        with self.assertRaises(ValueError):compose([self.b,self.a])

    def test_route_discrepancy(self):
        a=compose([self.a,self.b]); b=Transport('s','c','x','z',a.rotation,a.shift+[1,0],(SourcePin('C','3'),))
        self.assertEqual(discrepancy(a,b,versions=self.versions),(0.,1.))
        errors,accept=agreement(a,b,[[1,2],[5,6]],versions=self.versions,tolerance=.5)
        np.testing.assert_array_equal(errors,[1.,1.]); self.assertFalse(accept.any())

    def test_region_mapping_qualifies_all_sources(self):
        r=Region('x',np.eye(2),[-1,-1],[1,1],(SourcePin('C','3'),))
        m=compose([self.a,self.b]); mapped=m.reorient_region(r,versions=self.versions)
        pts=np.array([[0.,0.],[2.,2.]])
        np.testing.assert_array_equal(mapped.membership(m.apply(pts,versions=self.versions)),r.membership(pts))
        self.assertEqual(len(mapped.pins),3)
        with self.assertRaises(ValueError):m.reorient_region(r,versions={'A':'1','B':'2'})

    def test_cross_context_stale_and_conflicting_reject(self):
        foreign=Transport('s','other','y','z',self.r,[1,2],(SourcePin('B','2'),))
        with self.assertRaises(ValueError):self.a.then(foreign)
        with self.assertRaises(ValueError):self.a.apply([0,0],versions={'A':'old'})
        conflict=Transport('s','c','y','z',self.r,[1,2],(SourcePin('A','new'),))
        with self.assertRaises(ValueError):self.a.then(conflict)

if __name__=='__main__':unittest.main()

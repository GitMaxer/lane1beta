import unittest
import numpy as np
from .paged import PagedMemory
from ..y281.moments import TransitionMemory
class TestPaged(unittest.TestCase):
    def test_exact_lifecycle(self):
        r=np.random.default_rng(42);u=np.linalg.qr(r.normal(size=(16,8)))[0]
        a=TransitionMemory('o','g',u,32);b=PagedMemory('o','g',u,32,8)
        x=r.normal(size=(16,3,16));y=x+r.normal(size=x.shape)*.1
        for i in range(len(x)):
            for m in (a,b):m.replace(str(i),0,'r',x[i],y[i],expected_root=m.root)
        def compare():
            p=a.compile(.1,expected_root=a.root);q=b.compile(.1,expected_root=b.root)
            np.testing.assert_allclose(q.A,p.A,atol=2e-12);np.testing.assert_allclose(q.b,p.b,atol=2e-12)
            np.testing.assert_allclose(a.predict(x[0],p,expected_root=a.root),b.predict(x[0],q,expected_root=b.root),atol=2e-12)
        compare();old=b.compile(.1,expected_root=b.root)
        for i in (0,7,8,15):
            for m in (a,b):m.revoke(str(i),0,'r',expected_root=m.root)
            compare()
        with self.assertRaises(ValueError):b.predict(x[0],old,expected_root=b.root)
        for i in (0,7,8,15):
            for m in (a,b):m.replace(str(i),1,'r2',x[i]+.1,y[i],expected_root=m.root)
            compare()
    def test_empty_page_and_capacity(self):
        b=PagedMemory('o','g',np.eye(4),3,2);x=np.ones((2,4))
        for s in ('a','b','c'):b.replace(s,0,'r',x,x,expected_root=b.root)
        for s in ('a','b'):b.revoke(s,0,'r',expected_root=b.root)
        self.assertIsNone(b._tree.left.moment);root=b.root
        with self.assertRaises(ValueError):b.replace('new',0,'p',x,x,expected_root=root)
        self.assertEqual(root,b.root)
if __name__=='__main__':unittest.main()

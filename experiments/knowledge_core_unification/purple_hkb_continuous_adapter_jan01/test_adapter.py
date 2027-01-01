import unittest
import numpy as np
from ..purple_hkb_deep_law_jan01.models import freeze,tt_shapes
from ..purple_hkb_triple_route_jan01.routes import all_cells
from .fixture import choose
from .model import features,design,fit,guard,values,support
from .gate import HEADER,make_record,decode
class Lib:
    def __init__(self):
        rng=np.random.default_rng(9987);self.s=freeze('tt',2,[rng.normal(size=s)*.65 for s in tt_shapes((4,4,4,4,4,2),2)])
    def axis(self,f):return 1
    def base(self,f):return self.s
    def current(self,f):return True
    def prior_digest(self,f):return bytes([f])*32
class Adapter(unittest.TestCase):
    def setUp(self):
        self.lib=Lib();self.cells=all_cells(0);pool=list(map(tuple,self.cells))
        c,pool,_=choose(pool,32,1);g,pool,_=choose(pool,32,2);x,pool,_=choose(pool,12,3)
        self.x=np.array(x);self.c=np.array(c);self.g=np.array(g)
        self.blob=(np.random.default_rng(1).normal(size=8)*.04).astype('<f8').tobytes()
        self.y=values(self.lib,0,2,1,self.blob,self.x);self.cy=values(self.lib,0,2,1,self.blob,self.c);self.gy=values(self.lib,0,2,1,self.blob,self.g)
    def test_exact_typed_fit_and_independent_guard(self):
        b,m=fit(self.lib,0,0,2,1,self.x,self.y,self.c,self.cy,30_000_000)
        self.assertIsNotNone(b,m);self.assertEqual(m['params'],8);ref,rr=fit(self.lib,0,0,2,1,self.x,self.y,self.c,self.cy,30_000_000,False);self.assertEqual(b,ref);self.assertTrue(m['fit_span']['ok']and m['cal_span']['ok'])
        ok,g=guard(self.lib,0,0,2,1,b,self.g,self.gy);self.assertTrue(ok,g)
        np.testing.assert_allclose(values(self.lib,0,2,1,b,self.cells),values(self.lib,0,2,1,self.blob,self.cells),rtol=0,atol=1e-10)
    def test_single_and_unrestricted_controls(self):
        b,m=fit(self.lib,0,0,7,0,self.x,self.y,self.c,self.cy,30_000_000);self.assertIsNone(b)
        b,m=fit(self.lib,0,0,2,4,self.x,self.y,self.c,self.cy,30_000_000);self.assertIsNone(b);self.assertEqual(m['params'],16)
    def test_missing_phase_joint_and_nonstationarity(self):
        x=self.cells[~((self.cells[:,0]==0)&(self.cells[:,2]==1))];ok,s=support(x,0,2,1);self.assertFalse(ok);self.assertTrue(s['marginal']and s['typed_categories'])
        ok,m=guard(self.lib,0,0,2,1,self.blob,x,values(self.lib,0,2,1,self.blob,x));self.assertFalse(ok)
        ok,m=guard(self.lib,0,0,2,1,self.blob,self.g,self.gy+.03);self.assertFalse(ok)
    def test_exact_record(self):
        b=self.blob;m={'fit':12,'cal':32,'cal_max':0.};g={'guard':32,'q':0.};p=make_record(0,2,1,m,g,b'a'*32,b'b'*32,b'c'*32,b)
        self.assertEqual(len(p),HEADER.size+64);self.assertEqual(decode(p)[-1],b)
        with self.assertRaises((ValueError,TypeError)):decode(p[:-1])
if __name__=='__main__':unittest.main()

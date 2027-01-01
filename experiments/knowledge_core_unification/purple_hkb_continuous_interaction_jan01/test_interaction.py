import unittest
from itertools import combinations
import numpy as np
from ..purple_hkb_continuous_adapter_jan01.test_adapter import Lib
from ..purple_hkb_triple_route_jan01.routes import all_cells
from .fixture import choose
from .model import pair_code,pair_kind,features,fit,guard,values,support
from .gate import HEADER,make_record,decode
class Interaction(unittest.TestCase):
    def setUp(self):
        self.lib=Lib();self.cells=all_cells(0);pool=list(map(tuple,self.cells));c,pool,_=choose(pool,64,1,True);g,pool,_=choose(pool,64,2,True);x,pool,_=choose(pool,24,3)
        self.x=np.array(x);self.c=np.array(c);self.g=np.array(g);self.code=pair_code(2,3)
    def test_product_exact_and_strong_controls(self):
        x=self.x[:12];k=pair_kind(0,0);blob=(np.random.default_rng(1).normal(size=8)*.04).astype('<f8').tobytes()
        y=values(self.lib,0,self.code,k,blob,x);cy=values(self.lib,0,self.code,k,blob,self.c);gy=values(self.lib,0,self.code,k,blob,self.g)
        b,m=fit(self.lib,0,0,self.code,k,x,y,self.c,cy,30_000_000);self.assertIsNotNone(b,m);self.assertEqual(m['params'],8)
        r,_=fit(self.lib,0,0,self.code,k,x,y,self.c,cy,30_000_000,False);self.assertEqual(b,r)
        ok,g=guard(self.lib,0,0,self.code,k,b,self.g,gy);self.assertTrue(ok,g)
        np.testing.assert_allclose(values(self.lib,0,self.code,k,b,self.cells),values(self.lib,0,self.code,k,blob,self.cells),rtol=0,atol=1e-10)
        for a,k0 in [(2,1),(3,1),(self.code,pair_kind(0,1)),(self.code,32)]:
            q,m=fit(self.lib,0,0,a,k0,x,y,self.c,cy,30_000_000);self.assertIsNone(q,m)
    def test_full_interaction(self):
        k=pair_kind(0,2);blob=(np.random.default_rng(2).normal(size=16)*.025).astype('<f8').tobytes()
        y=values(self.lib,0,self.code,k,blob,self.x);cy=values(self.lib,0,self.code,k,blob,self.c);gy=values(self.lib,0,self.code,k,blob,self.g)
        b,m=fit(self.lib,0,0,self.code,k,self.x,y,self.c,cy,30_000_000);self.assertIsNotNone(b,m);self.assertTrue(guard(self.lib,0,0,self.code,k,b,self.g,gy)[0])
        q,_=fit(self.lib,0,0,self.code,pair_kind(0,1),self.x,y,self.c,cy,30_000_000);self.assertIsNone(q)
    def test_missing_triple_with_all_pairs(self):
        z=self.cells[~((self.cells[:,0]==0)&(self.cells[:,2]==1)&(self.cells[:,3]==1))]
        for a,b in combinations((0,2,3),2):self.assertEqual({(v[a],v[b])for v in z},{(v[a],v[b])for v in self.cells})
        ok,m=support(z,0,self.code,pair_kind(0,0));self.assertFalse(ok);self.assertTrue(m['marginal']and m['typed_categories'])
        self.assertEqual(m['missing_phase_joint'],[(0,1,1)])
    def test_record_and_unrestricted_shape(self):
        self.assertEqual(features(self.lib,0,self.code,32).shape,(16,16));blob=np.zeros(16,dtype='<f8').tobytes();p=make_record(0,self.code,pair_kind(0,2),{'fit':24,'cal':64,'cal_max':0.},{'guard':64,'q':0.},b'a'*32,b'b'*32,b'c'*32,blob)
        self.assertEqual(len(p),HEADER.size+128);self.assertEqual(decode(p)[-1],blob)
if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from ..purple_hkb_continuous_adapter_jan01.test_adapter import Lib as BaseLib
from ..purple_hkb_triple_route_jan01.routes import all_cells
from .fixture import allocate
from .model import Candidate,FULL,params,packed_fixed,predict,direct_fit,compressed,prove,guard,svd_compress,pair_code
from .gate import make_record,candidate,decode
class Lib(BaseLib):n=1
class DirectPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib=Lib();cls.axis=pair_code(2,3);q,cls.meta=allocate(cls.lib,(2,3),42,3,64);cls.x=np.asarray(q['fit']);cls.c=np.asarray(q['cal']);cls.g=np.asarray(q['guard']);cls.h=np.asarray(q['held']);cls.q=q
    def truth(self,r):
        rng=np.random.default_rng(42+r);beta=rng.normal(size=(1,4))*.01+rng.normal(size=(16,r))@rng.normal(size=(r,4))*.015;c=Candidate(0,self.axis,FULL,(),beta.astype('<f8').tobytes(),5e-8);scale=max(1.,np.max(abs(predict(self.lib,c,all_cells(0))-.5))/.3);return Candidate(0,self.axis,FULL,(),(beta/scale).astype('<f8').tobytes(),5e-8)
    def test_metadata_disjoint_and_joint(self):
        flat=sum(self.q.values(),[]);self.assertEqual(len(flat),256);self.assertEqual(len(set(flat)),256);self.assertTrue(self.meta['held_reserved_first']);self.assertGreater(self.meta['min_condition'],1e-4)
        for a in ('cal','guard','held'):self.assertEqual(len({(z[0],z[2],z[3])for z in self.q[a]}),32)
    def test_rank1_and_rank2_compression_with_actual_output_proof(self):
        for r in (1,2):
            c=self.truth(r);y=predict(self.lib,c,self.x);cy=predict(self.lib,c,self.c);gy=predict(self.lib,c,self.g);data,m=direct_fit(self.lib,0,self.axis,self.x,y,self.c,cy,5e-8);self.assertIsNotNone(data,m)
            q,p=compressed(self.lib,0,self.axis,r,data,self.x,y,self.c,cy,5e-8,30_000_000);self.assertIsNotNone(q,p);q=Candidate(q.fam,q.axis,q.rank,q.anchors,q.theta().astype('<f4').tobytes(),q.fit_eps,4)
            ok,b=prove(self.lib,q,data,self.x,y,self.c,cy,5e-8,True);self.assertTrue(ok,b);self.assertEqual(len(q.blob),params(16,r)*4);self.assertTrue(guard(self.lib,q,self.g,gy)[0]);self.assertFalse(guard(self.lib,q,self.g[self.g[:,2]!=0],gy[self.g[:,2]!=0])[0]);self.assertLess(np.max(abs(predict(self.lib,q,self.h)-predict(self.lib,c,self.h))),1e-6)
            raw=make_record(q,{**m,'cal_max':b['cal_max']},{'guard':len(self.g),'guard_max':1e-8},bytes(32),bytes(32),bytes(32),b['bound'],True);self.assertEqual(candidate(raw),q)
            with self.assertRaises(ValueError):decode(raw[:-1])
    def test_packed_full_width_exact_decode(self):
        c=self.truth(3)
        for bits in range(18,24):
            q=packed_fixed(c,bits);self.assertEqual(len(q.blob),5+(64*bits+7)//8);self.assertEqual(q.count(),64);self.assertEqual(q.precision,0)
            raw=make_record(q,{'fit':len(self.x),'cal':len(self.c),'cal_max':1e-8},{'guard':len(self.g),'guard_max':1e-8},bytes(32),bytes(32),bytes(32),1e-7,True);self.assertEqual(candidate(raw),q);np.testing.assert_array_equal(candidate(raw).theta(),q.theta())
    def test_invalid_finite_packed_and_allocation(self):
        c=self.truth(3)
        for bits in (17,24):
            with self.assertRaises(ValueError):packed_fixed(c,bits)
        v=c.theta().copy();v[0]=np.nan
        bad=Candidate(c.fam,c.axis,c.rank,c.anchors,v.astype("<f8").tobytes(),c.fit_eps)
        with self.assertRaises(ValueError):packed_fixed(bad,20)
        for pair in ((2,2),(0,3),(-1,4),(2,9)):
            with self.assertRaises(ValueError):allocate(self.lib,pair,42)
    def test_partial_fit_span_and_rank3_refusal(self):
        c=self.truth(3);y=predict(self.lib,c,self.x);cy=predict(self.lib,c,self.c);m=(self.x[:,2]==0)&(self.x[:,3]==0)&(self.x[:,0]==1);d,r=direct_fit(self.lib,0,self.axis,self.x[~m],y[~m],self.c,cy,5e-8);self.assertIsNone(d);self.assertIn('rowspace',r['reason'])
        d,r=direct_fit(self.lib,0,self.axis,self.x,y,self.c,cy,5e-8);self.assertIsNotNone(d,r);q,p=compressed(self.lib,0,self.axis,2,d,self.x,y,self.c,cy,5e-8,5_000_000);self.assertIsNotNone(q,p);ok,b=prove(self.lib,q,d,self.x,y,self.c,cy,5e-8,True);self.assertFalse(ok,b)
        ok,b=prove(self.lib,c,d,self.x,y,self.c,cy,5e-8,True);self.assertTrue(ok,b)
if __name__=='__main__':unittest.main()

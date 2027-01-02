import os
import unittest
from .benchmark_pipeline import load_actual
from .support_read import read_support
from .proofs import Query

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'requires exact external HKB Ultimate core')
class SupportReadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_actual(os.environ['GOA_HKB_CORE_PATH'])
    def fixture(self,kind):
        h=self.h;entities={x:'T' for x in ('s','a','b','wrong')};roles=tuple(h.Role(r,'T','T') for r in ('x','y','head'))
        facts=[h.Fact('x','C','s','x','a','body1'),h.Fact('y','C','a','y','b','body2')]
        if kind!='inferred':facts.append(h.Fact('h','C','s','head','wrong' if kind=='collision' else 'b','body1' if kind=='dependent' else 'independent'))
        w=h.Map(entities,roles,tuple(facts));law=h.Law('law',('x','y'),'head');return w,(law,),Query('s','head')
    def test_support_matches_actual_hkb_and_no_fact_promotion(self):
        for kind in ('supported','dependent','inferred','collision'):
            w,l,q=self.fixture(kind);before=w.version;truth=self.h.read(w,l,'C','s')
            for method in ('complement_scalar','masked','masked_blockers'):
                r=read_support(w,owner='owner',context='C',query=q,laws=l,budget=4096,method=method)
                self.assertLessEqual(r.work_units,4096);self.assertFalse(r.execution_permitted);self.assertEqual(w.version,before)
                if kind=='collision':self.assertEqual(r.status,'refused');continue
                self.assertEqual(r.status,'conditional_'+truth.status)
                self.assertTrue(r.path.independent_plan);self.assertTrue(r.support.complete)
                if kind=='supported':
                    witness=r.support.values[0].witness
                    self.assertNotIn(witness.head.source,{h.receipts[0].source for h in witness.path})
                    self.assertEqual(tuple(h.predicate for h in witness.path),('x','y'))
    def test_budget_and_object_gate(self):
        w,l,q=self.fixture('supported')
        for cap in range(0,512,7):
            r=read_support(w,owner='owner',context='C',query=q,laws=l,budget=cap)
            self.assertLessEqual(r.work_units,cap)
            self.assertFalse(r.execution_permitted)
            if r.status=='conditional_supported':self.assertTrue(r.support.complete)
        with self.assertRaises(ValueError):
            read_support(w,owner='owner',context='C',query=Query('s','head','b'),laws=l,budget=1024)

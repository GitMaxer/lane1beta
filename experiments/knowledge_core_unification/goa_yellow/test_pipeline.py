import os
import unittest
from .benchmark_pipeline import load_actual, world
from .pipeline import read
from .proofs import Query
from .adaptive_routing import Mode


@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'requires exact external HKB Ultimate core')
class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_actual(os.environ['GOA_HKB_CORE_PATH'])

    def test_direct_and_tiny_caps(self):
        m,p,rules,expected=world(self.h,30101,'direct',256)
        q=Query(p,'head')
        for cap in range(0,91):
            out=read(m,owner='owner',scope='C',query=q,rules=rules,budget=cap)
            self.assertLessEqual(out.charged,cap)
            if out.result and out.result.status=='fact':
                self.assertEqual(tuple(w.object for w in out.result.witnesses),expected[1]);self.assertEqual(len(out.stages),1)
        self.assertEqual(read(m,owner='owner',scope='C',query=q,budget=512).stages[0].mode,Mode.FAST)

    def test_all_families_exact_and_scale(self):
        for family in ('direct','chain2','chain3','chain4','missing','conflict','head_collision','stale_law'):
            vals=[]
            for sz in (0,1000):
                m,p,rules,expected=world(self.h,30102,family,sz)
                original=m.version
                out=read(m,owner='owner',scope='C',query=Query(p,'head'),rules=rules,budget=1024,audit_rules=family=='head_collision')
                status=out.result.status
                values=tuple(w.object for w in out.result.witnesses) if status in ('fact','derived') else ()
                self.assertEqual((status,values),expected)
                self.assertFalse(out.execution_permitted);self.assertEqual(m.version,original)
                vals.append((status,values,out.charged))
            self.assertEqual(vals[0],vals[1])

    def test_refused_model_does_not_authorize_guess(self):
        from .adaptive_routing import AdaptiveRouter
        m,p,rules,_=world(self.h,30101,'chain2',0)
        out=read(m,owner='owner',scope='C',query=Query(p,'head'),rules=rules,budget=1024,router=AdaptiveRouter((),.1,.2))
        self.assertEqual(out.stop,'policy_stop_unresolved')
        self.assertNotIn(out.result.status,('fact','derived'))

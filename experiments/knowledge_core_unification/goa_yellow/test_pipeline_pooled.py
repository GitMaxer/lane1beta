import os
import unittest
from .benchmark_pipeline import load_actual, world
from .pipeline_pooled import read_pooled
from .proofs import Query
from .adaptive_routing import Mode, AdaptiveRouter


@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'requires exact external HKB Ultimate core')
class TestPooledPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_actual(os.environ['GOA_HKB_CORE_PATH'])

    def test_equal_meter_and_all_caps(self):
        for f in ('direct','chain2','chain3','chain4','missing','conflict','head_collision','stale_law'):
            m,p,rules,expected=world(self.h,30211,f,64)
            before=m.version
            for cap in (0,1,8,9,16,24,32,48,64,96,128,256,512,1024):
                out=read_pooled(m,owner='owner',scope='C',query=Query(p,'head'),rules=rules,budget=cap,audit_rules=f=='head_collision')
                self.assertLessEqual(out.charged,cap)
                self.assertEqual(out.charged,sum(s.measured for s in out.stages))
                for s in out.stages:
                    self.assertEqual(s.measured,s.extraction.work_units+s.verification.work_units+(s.result.work if s.result else 0))
                    self.assertLessEqual(s.measured,s.reserve)
                if out.result and out.result.status in ('fact','derived'):
                    self.assertEqual((out.result.status,tuple(w.object for w in out.result.witnesses)),expected)
                self.assertFalse(out.execution_permitted)
                self.assertEqual(m.version,before)
            self.assertEqual(out.result.status,expected[0])

    def test_audit_no_provisional_fact_promoted(self):
        m,p,rules,_=world(self.h,30217,'head_collision',0)
        out=read_pooled(m,owner='owner',scope='C',query=Query(p,'head'),rules=rules,budget=1024,audit_rules=True,router=AdaptiveRouter((),.1,.2))
        self.assertEqual(out.stages[0].result.status,'fact')
        self.assertIsNone(out.result)
        self.assertEqual(out.stop,'audit_unresolved')
        self.assertEqual(read_pooled(m,owner='owner',scope='C',query=Query(p,'head'),rules=rules,budget=1024,audit_rules=True).result.status,'refused')

    def test_direct_never_escalates_and_scale(self):
        results=[]
        for sz in (0,2000):
            m,p,rules,expected=world(self.h,30223,'direct',sz)
            out=read_pooled(m,owner='owner',scope='C',query=Query(p,'head'),rules=rules,budget=512)
            self.assertEqual(tuple(s.mode for s in out.stages),(Mode.FAST,))
            self.assertEqual(out.result.status,'fact')
            results.append((out.charged,tuple(w.object for w in out.result.witnesses)))
        self.assertEqual(*results)

import os,unittest
from dataclasses import replace
try:
    from .evidence_source_sequence import *
    from .benchmark_proofs_hkb import load_core
    from .hkb_direct import bind_hkb_read
    from .test_nested_source_independence import fixture
    from .test_nested_evidence_obligations import oracle_plans,normalized
    from .law_catalog import caller_catalog_pin
except ImportError:
    from evidence_source_sequence import *
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    from experiments.knowledge_core_unification.goa_yellow.test_nested_source_independence import fixture
    from experiments.knowledge_core_unification.goa_yellow.test_nested_evidence_obligations import oracle_plans,normalized
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class EvidenceSequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def make(self,safe=False):
        w,laws,q=fixture(self.h,safe=safe);pin,_=caller_catalog_pin(self.b,w,laws,owner='owner',context='scope');return w,laws,q,pin
    def test_explicit_source_then_frontier_current_exact(self):
        for safe in (True,False):
            w,laws,q,p=self.make(safe);r=plan_evidence_sequence(self.b,w,q,pin=p,laws=laws,offers=(EvidenceOffer('source',100000),EvidenceOffer('frontier',100000)),total_work_units=200000)
            self.assertEqual(r.status,'qualified_sequence',[(x.status,x.reason) for x in r.stages]);a,b=r.stages
            self.assertTrue(a.qualified and b.qualified);self.assertIsNotNone(a.source);self.assertIsNone(a.frontier);self.assertIsNone(b.source);self.assertTrue(b.reused_source)
            self.assertTrue(b.frontier.frontier_independently_verified);self.assertEqual(normalized(b.frontier),oracle_plans(w,laws,q));self.assertIs(b.frontier.source,a.source);self.assertEqual(b.source_work,0);self.assertGreater(b.frontier.witness_work,0)
            self.assertFalse(r.hkb_support_qualified or r.execution_permitted or r.write_permitted);self.assertEqual(sum(x.work for x in r.stages),r.work_units)
    def test_frontier_defer_retains_only_actual_qualified_source(self):
        w,laws,q,p=self.make();r=plan_evidence_sequence(self.b,w,q,pin=p,laws=laws,offers=(EvidenceOffer('source',100000),EvidenceOffer('frontier',16),EvidenceOffer('frontier',100000)),total_work_units=200016)
        self.assertTrue(r.stages[0].qualified);self.assertFalse(r.stages[1].qualified);self.assertIsNone(r.stages[1].frontier);self.assertTrue(r.stages[2].qualified);self.assertTrue(r.stages[2].reused_source);self.assertEqual(r.best_frontier,2)
    def test_no_external_source_or_catalog_and_stale(self):
        w,laws,q,p=self.make();r=plan_evidence_sequence(self.b,w,q,pin=p,laws=laws,offers=(EvidenceOffer('source',100000),),total_work_units=100000)
        self.assertTrue(r.stages[0].qualified);self.assertIsNone(r.best_frontier)
        with self.assertRaises(TypeError):plan_evidence_sequence(self.b,w,q,pin=p,laws=laws,offers=(EvidenceOffer('frontier',100000),),total_work_units=100000,source=r.stages[0].source)
        with self.assertRaises(TypeError):plan_evidence_sequence(self.b,w,q,pin=p,laws=laws,offers=(EvidenceOffer('frontier',100000),),total_work_units=100000,catalog=None)
        bad=w.revise(retract=(w.facts[0].key,));r=plan_evidence_sequence(self.b,bad,q,pin=p,laws=laws,offers=(EvidenceOffer('frontier',100000),),total_work_units=100000);self.assertEqual(r.status,'refused')
        r=plan_evidence_sequence(self.b,w,q,pin=p,laws=laws[:-1],offers=(EvidenceOffer('frontier',100000),),total_work_units=100000);self.assertEqual(r.status,'refused');self.assertIsNone(r.best_frontier)
    def test_hard_caps_no_partial_frontier_and_cold_parity(self):
        w,laws,q,p=self.make();version=w.version
        for cap in (0,128,512,1024,4096,8192,32768,100000):
            r=plan_evidence_sequence(self.b,w,q,pin=p,laws=laws,offers=(EvidenceOffer('frontier',cap//2),EvidenceOffer('frontier',cap)),total_work_units=cap)
            self.assertLessEqual(r.work_units,cap);self.assertEqual(w.version,version)
            for x in r.stages:
                self.assertEqual(x.work,x.catalog_work+x.source_work+x.frontier_work)
                if x.qualified:self.assertEqual(normalized(x.frontier),oracle_plans(w,laws,q))
                else:self.assertIsNone(x.frontier)
    def test_unknown_questions_no_unqualified_source_reuse(self):
        h=self.h;w=h.Map({'a':'T','b':'T'},(h.Role('x','T','T',False),h.Role('h','T','T',False)),(h.Fact('other','scope','b','x','a','s'),));laws=(h.Law('L',('x',),'h'),);q=Query('a','h');p,_=caller_catalog_pin(self.b,w,laws,owner='owner',context='scope')
        r=plan_evidence_sequence(self.b,w,q,pin=p,laws=laws,offers=(EvidenceOffer('source',100000),EvidenceOffer('frontier',100000)),total_work_units=200000)
        self.assertFalse(r.stages[0].qualified);self.assertIsNone(r.stages[0].source);self.assertTrue(r.stages[1].qualified,r.stages[1].reason);self.assertEqual(r.stages[1].frontier.status,'unknown_questions_only');self.assertFalse(r.stages[1].reused_source)
    def test_tampered_later_source_or_frontier_refused(self):
        import sys
        from unittest.mock import patch
        mod=sys.modules[plan_evidence_sequence.__module__];w,laws,q,p=self.make();orig=mod._routes
        def corrupt(*a,**kw):
            r,n,s=orig(*a,**kw)
            # Omit an actual known candidate route; independent frontier cert
            # must fail or refuse, no positive result returned.
            return r[:-1],n,s
        with patch.object(mod,'_routes',side_effect=corrupt):r=plan_evidence_sequence(self.b,w,q,pin=p,laws=laws,offers=(EvidenceOffer('source',100000),EvidenceOffer('frontier',100000)),total_work_units=200000)
        self.assertIsNone(r.best_frontier);self.assertIsNone(r.stages[-1].frontier)

if __name__=='__main__':unittest.main()

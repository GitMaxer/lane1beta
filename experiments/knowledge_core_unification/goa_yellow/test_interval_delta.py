import os,unittest
from dataclasses import replace
try:
    from .incremental_interval_delta import DeltaIntervalSearch,issue_delta_interval,_issue_trusted_current_graph
    from .incremental_interval import audit_interval_state
    from .benchmark_incremental_interval import fixture,load_actual
    from .extraction import GraphRequest,ExtractionBudget,extract_view
    from .hkb_direct import bind_hkb_read
except ImportError:
    from incremental_interval_delta import DeltaIntervalSearch,issue_delta_interval,_issue_trusted_current_graph
    from incremental_interval import audit_interval_state
    from benchmark_incremental_interval import fixture,load_actual
    from anytime_snapshot.extraction import GraphRequest,ExtractionBudget,extract_view
    from anytime_snapshot.hkb_direct import bind_hkb_read

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
class IntervalDeltaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_actual(os.environ['GOA_HKB_CORE_PATH']);cls.binding=bind_hkb_read(cls.h.read)
    def create(self,n=25,cap=30000):
        w,fg,opt,bw=fixture(self.h,237101,4,'cycle_join',n);t=object()
        return w,fg,opt,t,_issue_trusted_current_graph(self.binding,w,fg,token=t,total_budget=cap)
    def test_intermediate_delta_and_exact_full(self):
        w,fg,opt,t,s=self.create();last=None;total=0;events=0
        for cap in (128,512,1024,2048):
            z=s.advance(w,token=t,budget=cap);total+=z.work;events+=z.events
            self.assertEqual(z.total_work,total);self.assertEqual(z.work,z.solver_work+z.delta_verify_work+z.full_audit_work)
            if z.ok:
                a=audit_interval_state(fg.graph,z.state,100000)
                self.assertTrue(a.ok);self.assertEqual((a.lower,a.upper),(z.lower,z.upper))
                if last:self.assertGreaterEqual(z.lower,last.lower);self.assertLessEqual(z.upper,last.upper)
                if z.lower==z.upper:self.assertTrue(z.final_verified)
                last=z
        z=s.advance_final(w,token=t,budget=30000)
        self.assertTrue(z.ok and z.final_verified);self.assertEqual((z.lower,z.upper,opt),(2,2,2))
        self.assertGreater(z.full_audit_work,0);self.assertGreater(events+z.events,0)
        self.assertLessEqual(z.total_work,30000)
    def test_public_issue_forged_view_and_stale_refuse(self):
        w,fg,opt,bw=fixture(self.h,237103,5,'cycle_join',7)
        q=GraphRequest('owner',w.version,'C',('r',),1,subjects=tuple(w.entities),expected_scope_version=w.scope_versions['C'])
        eb=ExtractionBudget(max_seeds=16,max_nodes=32,max_rows=32,max_edges=32,max_lookups=32,max_role_checks=64,max_work_units=4096)
        view=extract_view(w,q,eb,owner='owner');self.assertTrue(view.complete)
        t=object()
        issue=issue_delta_interval(self.binding,w,view,owner='owner',token=t,verification_budget=eb,total_budget=30000)
        self.assertIsNotNone(issue.session)
        z=issue.session.advance_final(w,token=t,budget=30000)
        self.assertTrue(z.ok and z.final_verified);self.assertEqual((z.lower,z.upper),(opt,opt))
        self.assertLessEqual(issue.work_units+z.total_work,30000)
        # Caller cannot omit a real current edge/slot and call view complete.
        for bad in (replace(view,edges=view.edges[:-1]),replace(view,slots=view.slots[:-1]),replace(view,complete=False),fg):
            x=issue_delta_interval(self.binding,w,bad,owner='owner',token=object(),verification_budget=eb,total_budget=30000)
            self.assertIsNone(x.session)
        # Caller-supplied FactGraph/build receipt cannot open public session.
        with self.assertRaises(ValueError):DeltaIntervalSearch(object(),self.binding,w,replace(fg),token=object(),total_budget=30000)
        revised=w.revise(retract=(w.facts[0].key,))
        x=issue_delta_interval(self.binding,revised,view,owner='owner',token=object(),verification_budget=eb,total_budget=30000)
        self.assertIsNone(x.session)
    def test_foreign_token_and_revised_owner(self):
        w,fg,opt,t,s=self.create();a=s.advance(w,token=t,budget=1024)
        z=s.advance(w,token=object(),budget=32);self.assertFalse(z.ok)
        revised=w.revise(retract=(w.facts[0].key,))
        z=s.advance(revised,token=t,budget=32);self.assertFalse(z.ok)
        self.assertFalse(s.advance(w,token=t,budget=32).ok)
    def test_no_exact_without_full_final_audit(self):
        found=False
        for cap in range(500,1800,50):
            w,fg,opt,t,s=self.create(n=13,cap=30000)
            z=s.advance(w,token=t,budget=cap)
            if z.status=='final_audit_budget':
                found=True
                if z.ok:
                    self.assertFalse(z.final_verified);self.assertLess(z.lower,z.upper)
                f=s.advance_final(w,token=t,budget=30000)
                self.assertTrue(f.ok and f.final_verified);self.assertEqual((f.lower,f.upper),(opt,opt))
                break
        self.assertTrue(found)
    def test_tamper_of_published_receipt_not_accepted(self):
        w,fg,opt,t,s=self.create(n=13)
        z=s.advance(w,token=t,budget=1024);self.assertTrue(z.ok)
        forged=replace(z.state,upper=0)
        self.assertFalse(audit_interval_state(fg.graph,forged,100000).ok)
        # There is no state input to continuation. Detached forged receipt
        # cannot change internal verified state.
        with self.assertRaises(TypeError):s.advance(w,token=t,budget=1000,state=forged)
        f=s.advance_final(w,token=t,budget=30000)
        self.assertTrue(f.ok and f.final_verified)
    def test_wide_word_and_split_prefix(self):
        w,fg,opt,t,s=self.create(n=65,cap=100000);prev=None
        for cap in (1300,3900,13000):
            z=s.advance(w,token=t,budget=cap)
            if z.ok:
                if prev:self.assertEqual(z.state.splits[:len(prev.state.splits)],prev.state.splits)
                self.assertTrue(audit_interval_state(fg.graph,z.state,1000000).ok);prev=z
        z=s.advance_final(w,token=t,budget=100000)
        self.assertTrue(z.ok and z.final_verified);self.assertEqual((z.lower,z.upper),(opt,opt))

    def test_hybrid_middle_and_protected_final(self):
        for factor in (20,60,200,600):
            n=65;cap=n*factor;w,fg,opt,t,s=self.create(n=n,cap=cap)
            first=s.advance_hybrid(w,token=t,budget=min(cap//3,24*n))
            middle=s.advance_hybrid(w,token=t,budget=min(cap//3,48*n,cap-first.total_work))
            final=s.advance_final_hybrid(w,token=t,budget=cap-middle.total_work)
            self.assertTrue(final.ok and final.final_verified)
            self.assertLessEqual(final.total_work,cap)
            self.assertLessEqual(final.lower,opt);self.assertLessEqual(opt,final.upper)
            for z in (first,middle,final):
                if z.ok:
                    a=audit_interval_state(fg.graph,z.state,1000000)
                    self.assertTrue(a.ok);self.assertEqual((a.lower,a.upper),(z.lower,z.upper))
            if factor>=200:self.assertEqual((final.lower,final.upper),(opt,opt))
            if factor>=60:self.assertGreater(first.full_audit_work,0)
    def test_hybrid_public_issue_small_budget_refuses_setup(self):
        w,fg,opt,bw=fixture(self.h,237109,3,'cycle_join',7)
        q=GraphRequest('owner',w.version,'C',('r',),1,subjects=tuple(w.entities),expected_scope_version=w.scope_versions['C'])
        eb=ExtractionBudget(max_seeds=16,max_nodes=32,max_rows=32,max_edges=32,max_lookups=32,max_role_checks=64,max_work_units=4096)
        view=extract_view(w,q,eb,owner='owner')
        for cap in (0,4,16,64):
            issued=issue_delta_interval(self.binding,w,view,owner='owner',token=object(),verification_budget=eb,total_budget=cap)
            self.assertLessEqual(issued.work_units,cap)
            self.assertIsNone(issued.session)

if __name__=='__main__':unittest.main()

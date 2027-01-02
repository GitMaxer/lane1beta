import dataclasses, unittest
import numpy as np
from goa_lab import (World, Query, Fact, execute, MODES, BUDGETS, ACTIONS,
                     budget_policy, campaign, PRI)

class LabTests(unittest.TestCase):
    def setUp(self):
        self.w=World(391,12,64)
    def test_equal_actual_probe_envelopes(self):
        for q in self.w.queries(48):
            for m in MODES:
                for b in BUDGETS:
                    r=execute(self.w,q,m,b)
                    self.assertEqual(r.work.probes,b)
                    self.assertEqual(r.work.edge_reads+r.work.empty_reads+r.work.geo_reads,b)
                    self.assertEqual(r.work.edge_reads+r.work.geo_reads,r.work.dots)
                    self.assertLessEqual(r.productive_probes,b)
                    if m=='geo':self.assertNotEqual(r.kind,'proof')
    def test_authority_immutable(self):
        before=tuple(self.w.observed.items())
        for q in self.w.queries(20):execute(self.w,q,'refine',24)
        self.assertEqual(tuple(self.w.observed.items()),before)
    def test_explicit_decomposition_law(self):
        w=self.w;c=0;s=int(w.noncal[0]);r=0;a,b=PRI,PRI+1
        mid=int(w.gold[c,a,s]);t=int(w.gold[c,b,mid])
        w.observed[c,s,r]=()
        f1=Fact(-1,c,s,a,mid,True);f2=Fact(-2,c,mid,b,t,True)
        w.source[-1]=f1;w.source[-2]=f2
        w.observed[c,s,a]=(f1,);w.observed[c,mid,b]=(f2,)
        q=Query(s,c,(r,))
        path=execute(w,q,'path',16);ref=execute(w,q,'refine',16)
        self.assertNotEqual(path.kind,'proof')
        self.assertEqual(ref.kind,'proof');self.assertEqual(ref.answer,t)
        self.assertTrue(ref.verified_valid)
        self.assertFalse(w.certificate_check(q,t,((-2,-1),)))
        self.assertFalse(w.certificate_check(q,(t+1)%w.n,ref.certificate))
        self.assertFalse(w.certificate_check(dataclasses.replace(q,context=1),t,ref.certificate))
    def test_conflict_and_budget_fail_closed(self):
        w=self.w;s=int(w.noncal[0]);r=0;c=0
        facts=(Fact(-3,c,s,r,1,True),Fact(-4,c,s,r,2,True))
        w.observed[c,s,r]=facts;w.source.update({f.source:f for f in facts})
        for m in ('path','refine'):
            rr=execute(w,Query(s,c,(r,)),m,16)
            self.assertEqual(rr.kind,'abstain')
            self.assertEqual(rr.refusal,'conflict')
            rr=execute(w,Query(s,c,(r,)),m,1)
            self.assertNotEqual(rr.kind,'proof')
    def test_valid_certificate_wrong_truth(self):
        w=self.w;s=int(w.noncal[0]);q=Query(s,0,(0,))
        incorrect=(w.truth(q)+1)%w.n
        f=Fact(-5,0,s,0,incorrect,True);w.source[-5]=f
        w.observed[0,s,0]=(f,)
        rr=execute(w,q,'path',16)
        self.assertTrue(rr.verified_valid);self.assertFalse(rr.correct)
        self.assertEqual(rr.utility,-2.)
    def test_policy_exact_budget_prefix_and_terminal(self):
        rng=np.random.default_rng(76)
        for n in (1,2,5,17,100):
            for k in range(4):
                x=rng.normal(size=(n,len(ACTIONS)))
                a=budget_policy(x,k*.01)
                b=np.array([ACTIONS[i][1] for i in a])
                self.assertEqual(int(b.sum()),16*n)
                self.assertTrue(np.all(np.cumsum(b)<=16*np.arange(1,n+1)))
    def test_deterministic_digest(self):
        a=campaign(8,16,12,2,2,2,5682)
        b=campaign(8,16,12,2,2,2,5682)
        self.assertEqual(a['deterministic_sha256'],b['deterministic_sha256'])
        for label in ('held','drift'):
            for q in a[label]['pooled'].values():self.assertEqual(q['probes'],2*12*16)

if __name__=='__main__':unittest.main()

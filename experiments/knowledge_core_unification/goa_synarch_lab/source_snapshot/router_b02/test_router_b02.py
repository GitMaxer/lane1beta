import unittest, unittest.mock
import numpy as np
from l1 import World, Query, Fact, PRI
from router_b02 import (run_observed, audit, build_panel, fit_score, ood_fit,
    fit_lambda, choose_all, allocate, shuffled, campaign, DEPTHS, evaluate)
class Tests(unittest.TestCase):
    def test_no_hidden_truth_access_in_inference_or_fit(self):
        def trap(*a,**kw):raise AssertionError('hidden oracle used')
        with unittest.mock.patch.object(World,'truth',trap):
            fit=[build_panel(s,8,16,24,False,True) for s in (1,2)]
            model=fit_score(fit);g=ood_fit(fit);lam,_=fit_lambda(fit,model)
            held=build_panel(3,8,16,24,True,False)
            plans,info=choose_all(held,model,g,lam)
            self.assertEqual(len(plans['guarded_depth']),24)
            self.assertNotIn('feedback',held)
    def test_budget_and_simple_exact(self):
        r=np.random.default_rng(42)
        for n in (1,2,9,83):
            for _ in range(10):
                scores=r.normal(size=(n,3));eligible=r.random(n)>.4
                a,credit=allocate(scores,eligible,.01,True)
                self.assertEqual(int(DEPTHS[a].sum()),16*n)
                self.assertTrue(np.all(credit>=0))
                self.assertTrue(np.all(a[~eligible]==1))
                self.assertEqual(int(credit[-1]),0)
                b=shuffled(a,eligible,r)
                self.assertEqual(sorted(a.tolist()),sorted(b.tolist()))
                self.assertTrue(np.all(b[~eligible]==1))
    def test_observed_audit_refuses_disagreement(self):
        w=World(994,8,16);s=int(w.noncal[0]);c=0;r=0;mid=3
        w.observed[c,s,r]=(Fact(-1,c,s,r,1,True),)
        w.observed[c,s,PRI]=(Fact(-2,c,s,PRI,mid,True),)
        w.observed[c,mid,PRI+1]=(Fact(-3,c,mid,PRI+1,2,True),)
        self.assertEqual(audit(w,Query(s,c,(r,))),(None,0.,'disagreement'))
    def test_false_proof_oracle_separate(self):
        w=World(17,8,16);s=int(w.noncal[0]);q=Query(s,0,(0,))
        val=(w.truth(q)+1)%w.n
        f=Fact(-1,0,s,0,val,True)
        w.observed[0,s,0]=(f,);w.source[-1]=f
        r=run_observed(w,q,16)
        self.assertEqual(r.kind,'proof')
        correct,valid,u=evaluate(w,q,r)
        self.assertFalse(correct);self.assertTrue(valid);self.assertEqual(u,-2.)
    def test_protected_policy_exact_simple_held(self):
        fit=[build_panel(s,8,16,48,False,True) for s in (10,11)]
        model=fit_score(fit);g=ood_fit(fit);lam,_=fit_lambda(fit,model)
        held=build_panel(18,8,16,48,True,False)
        plans,_=choose_all(held,model,g,lam)
        mask=held['depth']==1
        for p in ('guarded_depth','protected_depth','static_depth_heuristic'):
            self.assertTrue(np.all(plans[p][mask]==plans['fixed_refine16'][mask]))
            self.assertEqual(int(DEPTHS[plans[p]].sum()),48*16)
    def test_reproducibility(self):
        x=campaign(8,16,16,2,2,2,393)
        y=campaign(8,16,16,2,2,2,393)
        self.assertEqual(x['sha256'],y['sha256'])
        for label in ('held','drift'):
            for r in x[label]['pooled'].values():self.assertEqual(r['probes'],2*16*16)
if __name__=='__main__':unittest.main()

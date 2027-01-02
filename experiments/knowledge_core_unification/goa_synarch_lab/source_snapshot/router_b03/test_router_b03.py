import unittest, unittest.mock
import numpy as np
from l1 import World,Query,Fact,Meter,PRI
from router_b02 import build_panel,fit_score,ood_fit,fit_lambda
from router_b03 import *
class Tests(unittest.TestCase):
    def test_truth_trap_fit_and_deployment(self):
        def trap(*a,**kw):raise AssertionError('hidden truth accessed')
        with unittest.mock.patch.object(World,'truth',trap):
            fit=[build_panel(s,8,16,24,False,True)for s in (41,42)]
            model=fit_score(fit);g=ood_fit(fit);lam,_=fit_lambda(fit,model)
            rel,_=fit_reliability([p['w']for p in fit])
            p=build_panel(43,8,16,32,False,False)
            rows,info=plan_rows(p,model,g,lam,rel)
            self.assertEqual(len(rows['guarded_independent_one']),32)
    def test_declared_alias_and_distinct_source_identity(self):
        w=World(719,8,16)
        c,p=next((c,p)for c in range(CTX)for p in range(PRI)if alias_family(w,c,p))
        # Different row IDs / roles but common provenance root.
        w.source[-1]=Fact(-1,c,1,p,2,True)
        w.source[-2]=Fact(-2,c,1,PRI+2*p,3,True)
        self.assertNotEqual(-1,-2);self.assertEqual(source_root(w,-1),source_root(w,-2))
        c,p=next((c,p)for c in range(CTX)for p in range(PRI)if not alias_family(w,c,p))
        w.source[-3]=Fact(-3,c,1,p,2,True)
        w.source[-4]=Fact(-4,c,1,PRI+2*p,3,True)
        self.assertNotEqual(source_root(w,-3),source_root(w,-4))
    def test_crosscheck_actual_budget_and_independence(self):
        w=World(731,8,16)
        for want_alias in (False,True):
            c,p=next((c,p)for c in range(CTX)for p in range(PRI)if alias_family(w,c,p)==want_alias)
            src,mid,end=1,2,3
            f=(Fact(-1,c,src,p,end,True),Fact(-2,c,src,PRI+2*p,mid,True),Fact(-3,c,mid,PRI+2*p+1,end,True))
            for a in f:w.source[a.source]=a;w.observed[c,a.subject,a.role]=(a,)
            q=Query(src,c,(p,));meter=Meter(w,q,24)
            info={'start':src,'end':end,'role':p,'direct':True,'oldroots':roots(w,(-1,))}
            status,metadata=alt_check(meter,w,info,'independent_one')
            self.assertEqual(status,'aliased'if want_alias else'independent')
            self.assertEqual(meter.work.probes,2)
            self.assertEqual(metadata,2)
            meter=Meter(w,q,1)
            status,_=alt_check(meter,w,info,'independent_one')
            self.assertEqual(status,'budget');self.assertEqual(meter.work.probes,1)
    def test_hidden_drift_observation_identity_and_gold_marginal(self):
        w=World(733,12,16);before=obs_digest(w)
        for variant in ('alias_correlated','hidden_correlated'):
            shifted,c=shifted_truth(w,variant)
            self.assertGreater(c['changed_primary_mapping'],0)
            self.assertEqual(obs_digest(w),before)
            self.assertTrue(np.array_equal(np.sort(shifted,axis=-1),np.sort(w.gold,axis=-1)))
    def test_simple_exact_and_quota_reproducibility(self):
        r=campaign(8,16,20,2,2,2,739)
        a=campaign(8,16,20,2,2,2,739)
        self.assertEqual(r['sha256'],a['sha256'])
        for label in ('held','drift','alias_correlated','hidden_correlated'):
            p=r[label]['pooled'];base=p['fixed_refine16']
            for name,v in p.items():
                self.assertEqual(v['probes'],2*20*16)
                if name.startswith('guarded_'):self.assertEqual(v['simple_utility'],base['simple_utility'])
        for label in ('alias_correlated','hidden_correlated'):
            for s,p in r[label]['worlds'].items():
                self.assertEqual(p['diagnostics']['policy_output_hashes'],r['held']['worlds'][s]['diagnostics']['policy_output_hashes'])
if __name__=='__main__':unittest.main()

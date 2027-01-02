import unittest
from episodic_lab import *
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.fam,cls.glob,cls.priors=fit()
    def test_partition_disjoint_and_exact(self):
        for f in FAMILIES:
            s=fixture(random.Random(4),f,6,"heterogeneous");m=Meter(10000000);ctx=setup(s,m);expected=oracle(s)
            for a in ARMS:
                out=[]
                for root in range(s.domains[0]):
                    z,_,_=partition(s,ctx,root,a,m);self.assertTrue(all(t[0]==root for t in z));out.extend(z)
                self.assertEqual(len(out),len(set(out)));self.assertEqual(set(out),set(expected))
    def test_online_observed_only_and_budget(self):
        s=fixture(random.Random(4),"square",8,"shift");q=Query(s.context,s.version,"all")
        a=run_policy(s,q,"square","online",1000000,self.fam,self.glob,self.priors)
        self.assertEqual(a["status"],"exact_finite_observed");self.assertLessEqual(a["explore"],6)
        self.assertEqual(set(a["tuples"]),set(oracle(s)))
        b=run_policy(s,q,"square","online",a["work"],self.fam,self.glob,self.priors)
        self.assertEqual(a["tuples"],b["tuples"])
        c=run_policy(s,q,"square","online",a["work"]-1,self.fam,self.glob,self.priors)
        self.assertEqual(c["status"],"deferred");self.assertIsNone(c["tuples"]);self.assertIsNone(c["count"])
    def test_fixed_plan_cost_not_charged_unused(self):
        s=fixture(random.Random(6),"path4",8,"stationary");q=Query(s.context,s.version,"all")
        a=run_policy(s,q,"path4","binary",1000000,self.fam,self.glob,self.priors)
        b=run_policy(s,q,"path4","online",1000000,self.fam,self.glob,self.priors)
        self.assertGreater(b["setup_work"],a["setup_work"])
    def test_wrong_family_refusal(self):
        s=fixture(random.Random(6),"triangle",8,"stationary");q=Query(s.context,s.version,"all")
        self.assertEqual(run_policy(s,q,"square","online",1000,self.fam,self.glob,self.priors)["status"],"refused")
    def test_stale_and_wrong_purpose(self):
        s=fixture(random.Random(6),"triangle",8,"stationary")
        for q in (Query("wrong",s.version,"all"),Query(s.context,"old","all"),Query(s.context,s.version,"count")):
            r=run_policy(s,q,"triangle","online",1000,self.fam,self.glob,self.priors);self.assertEqual(r["status"],"refused")
if __name__=="__main__":unittest.main()

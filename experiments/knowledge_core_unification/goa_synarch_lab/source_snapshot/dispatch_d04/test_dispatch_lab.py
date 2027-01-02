import unittest
from dispatch_lab import *
class Tests(unittest.TestCase):
    def test_exact_parity_all_shapes_methods(self):
        binding=bind_hkb_read(core.read)
        for family in FAMILIES:
            for reg in ("sparse","dense"):
                w,q=fixture(np.random.default_rng(42),family,reg,4)
                if "scope" not in w.scope_versions:continue
                expected=oracle(w,q)
                for m in range(4):
                    z=call(binding,w,q,m,10000000);self.assertEqual(z["count"],expected);self.assertTrue(z["verified"])
    def test_feature_observed_scope_and_budget(self):
        w,q=fixture(np.random.default_rng(11),"triangle","dense",4);f,fee,ns=features(w,q)
        self.assertGreater(fee,0);self.assertEqual(len(f),7)
        b=bind_hkb_read(core.read)
        cap=1000;z=call(b,w,q,0,cap-fee)
        self.assertLessEqual(z["work"]+fee,cap)
        if not z["verified"]:self.assertIsNone(z["count"])
    def test_ood_forces_internal(self):
        rows=[dict(family="square",f=[1.,2.,.1,.1,.1,.1,.1],work=[100,50,200,300]) for _ in range(6)]
        m,ood,work,_=select(np.array([100.,200.,.1,.1,.1,.1,.1]),"square",rows)
        self.assertTrue(ood);self.assertEqual(m,0);self.assertGreater(work,0)
    def test_stale_refusal(self):
        w,q=fixture(np.random.default_rng(12),"square","dense",4);w2=w.revise(retract=(w.facts[0].key,))
        z=call(bind_hkb_read(core.read),w2,q,0,100000);self.assertFalse(z["verified"]);self.assertIsNone(z["count"])
if __name__=="__main__":unittest.main()

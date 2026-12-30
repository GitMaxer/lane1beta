import dataclasses,math,unittest,torch
from mechanics import fixture,Guard,CASES,run_case
class Tests(unittest.TestCase):
    def setUp(self):self.W,self.x,self.old,self.held,self.l,self.r=fixture(CASES[0])
    def test_denies_eventless(self):
        with self.assertRaises(ValueError):Guard().consume(dataclasses.replace(self.r,eventful=False),self.x,self.l,self.W)
    def test_denies_unauthorized(self):
        with self.assertRaises(ValueError):Guard().consume(dataclasses.replace(self.r,authorized=False),self.x,self.l,self.W)
    def test_denies_STOP(self):
        with self.assertRaises(ValueError):Guard().consume(dataclasses.replace(self.r,position=1),self.x,self.l,self.W)
    def test_denies_duplicate(self):
        g=Guard();g.consume(self.r,self.x,self.l,self.W)
        with self.assertRaises(ValueError):g.consume(self.r,self.x,self.l,self.W)
    def test_denies_stale(self):
        self.W[2,0]+=1
        with self.assertRaises(ValueError):Guard().consume(self.r,self.x,self.l,self.W)
    def test_mechanics_equal_budget_angle_and_EOS(self):
        for c in CASES:
            r=run_case(c);a=r['arms'];self.assertLess(r['relative_applied_norm_spread'],2e-5)
            self.assertLess(abs(a['candidate']['angle']-a['angle_sham']['angle']),5e-6)
            self.assertLess(abs(a['candidate']['post']['target_EOS']-a['protected_stock']['post']['target_EOS']),1e-6)
            self.assertEqual(a['candidate']['old_anchor_max_score_drift'],0.)
            self.assertGreater(a['candidate']['post']['target_other'],a['protected_stock']['post']['target_other'])
    def test_already_correct_refusal(self):self.assertFalse(run_case(CASES[-1])['would_admit_without_sacrificing_EOS_increment'])
if __name__=='__main__':unittest.main()

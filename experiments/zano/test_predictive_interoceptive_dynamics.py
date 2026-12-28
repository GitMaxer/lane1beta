import unittest,itertools,math
from predictive_interoceptive_dynamics import (InteroceptionPolicy,renewal_hazards,renewal_tails,StateExpert,Reliability)


class InteroceptionTests(unittest.TestCase):
    def test_exact_renewal_distribution_by_enumeration(self):
        h=(.12,.21,.85,.4);prior=.3
        for age in (None,0,2,3):
            for req in (1,2,3):
                tails=renewal_tails(h,age,prior,8,req)
                for n in range(1,9):
                    vals=[]
                    for seq in itertools.product((0,1),repeat=n):
                        if sum(seq)<req:continue
                        a=age;p=1.
                        for x in seq:
                            q=prior if a is None else h[a];p*=q if x else 1-q
                            a=0 if x else (min(3,a+1) if a is not None else None)
                        vals.append(p)
                    self.assertAlmostEqual(tails[n],math.fsum(vals),places=13)
                self.assertEqual(tails[0],0.)
    def test_age_left_censored_and_cap(self):
        p=InteroceptionPolicy(age_cap=2)
        r=renewal_hazards((0,0,1,0,0,0,1,0),p)
        self.assertEqual(r["age"],1)
        self.assertEqual(r["counts"],(2,1,2));self.assertEqual(r["hits"],(0,0,1))
        z=renewal_hazards((0,0,0),p)
        self.assertIsNone(z["age"]);self.assertEqual(z["counts"],(0,0,0))
    def test_prequential_state_jump_uses_only_previous_observations(self):
        e=StateExpert(0,64,4,2,prefer_last=True)
        for i in range(12):e.observe(i,7)
        q=e.observe(12,2)
        self.assertEqual(q["prediction"].cutoff,11);self.assertEqual(q["prediction"].value,7)
        self.assertTrue(q["reset"]);self.assertEqual(q["error"],5)
        self.assertEqual(e.predict().value,2);self.assertGreater(e.predict().unsettled,0)
        for i in range(13,16):self.assertEqual(e.observe(i,2)["error"],0)
        self.assertEqual(e.predict().unsettled,0)
        with self.assertRaises(ValueError):e.observe(15,2)
    def test_noisy_regime_requires_two_residuals(self):
        e=StateExpert(2,16,4,2.5)
        for i in range(8):e.observe(i,4)
        self.assertFalse(e.observe(8,8)["reset"])
        self.assertTrue(e.observe(9,8)["reset"])
    def test_confidence_is_prequential_and_bounded(self):
        p=InteroceptionPolicy(min_reports=3,calibration_window=4)
        r=Reliability(p)
        for i in range(2):
            s=r.snapshot();self.assertIsNone(s["winner"])
            r.settle(bool(i),float(i),1-float(i),s["baseline"])
        s=r.snapshot();r.settle(True,1.,0.,s["baseline"])
        self.assertEqual(r.snapshot()["winner"],"renewal")
        for _ in range(5):r.settle(False,1.,0.,r.snapshot()["baseline"])
        self.assertEqual(r.snapshot()["count"],4);self.assertEqual(r.snapshot()["winner"],"adaptive_stationary")

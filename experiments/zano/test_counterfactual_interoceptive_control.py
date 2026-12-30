import itertools
import math
import unittest
from types import SimpleNamespace
from counterfactual_interoceptive_control import (ControlPolicy,coverage_pmf,action_value,
    VerdictRate,state_scenarios,compare_actions)
from predictive_interoceptive_dynamics import renewal_tails


class CounterfactualTests(unittest.TestCase):
    def test_exact_delayed_first_passage_by_exhaustive_enumeration(self):
        h=(.12,.8,.42);prior=.27
        for age in (None,0,1,2):
            for delay in (0,2,4):
                for req in (1,2,3):
                    pmf,timeout=coverage_pmf(h,age,prior,delay,3,5,req)
                    ref=[0.]*(delay+6);end=0.
                    for bits in itertools.product((0,1),repeat=delay+5):
                        a=age;p=1.;count=0;stop=None
                        for i,x in enumerate(bits,1):
                            v=prior if a is None else h[a];p*=v if x else 1-v
                            a=0 if x else (None if a is None else min(2,a+1))
                            if i>delay:count+=x
                            if stop is None and i>=delay+3 and count>=req:stop=i
                        if stop is None:end+=p
                        else:ref[stop]+=p
                    for a,b in zip(pmf,ref):self.assertAlmostEqual(a,b,places=12)
                    self.assertAlmostEqual(timeout,end,places=12)
    def test_no_delay_agrees_with_wave56_tails(self):
        h=(.2,.3,.9,.4)
        pmf,z=coverage_pmf(h,1,.4,0,4,16,2)
        tails=renewal_tails(h,1,.4,16,2)
        for t in range(4,17):self.assertAlmostEqual(sum(pmf[:t+1]),tails[t],places=13)
        self.assertAlmostEqual(z,1-tails[-1])
    def test_exact_budget_timeout_and_rejected_work(self):
        # 50% coverage at four later samples; 50% timeout at six.
        pmf=(0.,0.,0.,0.,.5,0.,0.)
        x=action_value(pmf,.5,0,2,4,50,100,4,100,True,.25,10)
        self.assertEqual(x["covered"],.5);self.assertEqual(x["funded"],.5)
        self.assertEqual(x["work"],16.);self.assertEqual(x["accepted"],.125)
        self.assertAlmostEqual(x["terminal_tokens"],43.5) # 0.5*(58-32-1)+0.5*62
        self.assertAlmostEqual(x["horizon_tokens"],53.5)
        for remaining,available in ((31,True),(100,False)):
            y=action_value(pmf,.5,0,2,4,50,100,4,remaining,available,.25,10)
            self.assertEqual(y["unfunded"],.5);self.assertEqual(y["work"],0)
            self.assertEqual(y["terminal_tokens"],60.)
    def test_delay_can_rescue_unfunded_candidate(self):
        h=dict(hazards=(1.,)*3,age=0,stationary=1.)
        s=dict(central=(5.,4.),empirical=((5.,4.,1.),))
        x=compare_actions(h,s,10,160,4,200,True,1.,4,4,16,2)
        self.assertEqual(x["early"]["funded"],0.)
        self.assertEqual(x["wait"]["funded"],1.)
        self.assertFalse(x["nominal_early"]);self.assertFalse(x["robust_early"])
        y=compare_actions(h,s,100,160,4,200,True,1.,4,4,16,2)
        self.assertTrue(y["nominal_early"]);self.assertTrue(y["robust_early"])
        self.assertGreater(y["advantage"],0.)
    def test_joint_state_and_prequential_verdict_rate(self):
        p=ControlPolicy(history=4,rate_window=4)
        rate=VerdictRate(p);self.assertEqual(rate.snapshot()["rate"],.5)
        for k in range(6):rate.observe(k%2==0,k>3)
        self.assertEqual(rate.snapshot(),dict(count=4,accepted=2,early_count=2,early_accepted=1,rate=.5))
        h=SimpleNamespace(rows=[SimpleNamespace(minted=2 if k%2 else 6,suffix_ticks=7 if k%2 else 4) for k in range(8)])
        state={k:SimpleNamespace(value=v) for k,v in (("minted",6.),("ticks",4.))}
        s=state_scenarios(h,state,p)
        self.assertEqual(s["empirical"],((2.,7.,.5),(6.,4.,.5)))
        self.assertEqual(sum(r[2] for r in s["empirical"]),1)
    def test_invalid_probability_rejected(self):
        for args in (((.1,.2,2.),0,.5,0,4,8,2),((.1,.2,.3),3,.5,0,4,8,2)):
            with self.assertRaises(ValueError):coverage_pmf(*args)
        with self.assertRaises(ValueError):action_value((.5,.5),0,0,1,4,20,100,4,100,True,.5,10)

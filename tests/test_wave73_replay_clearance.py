"""Pure budget/admission contracts; actual tensor writes tested separately."""
import math
import unittest
from types import SimpleNamespace as NS
from ziwago.organism.replay_clearance import clearance_fraction, EXTRA_BUDGET_FRACTION, FAST_RATE
from ziwago.organism.retention_aging import aging_scope, current_aging_scope, commit_clearance


class ClearanceContracts(unittest.TestCase):
    def owner(self):
        return NS(learning_enabled=True,life=NS(learning_enabled=True,training_active=False),
                  chemistry=NS(tick=10,is_awake=True),moe_cortex=NS(columns=[]))

    def test_fraction_real_budget_and_rate_limit(self):
        for post in (0., .0001, .1, 1.):
            for fast in (.00001, .01, .2, .8):
                for ticks in (1, 512):
                    r,q=clearance_fraction(post,fast,ticks,1.)
                    self.assertGreaterEqual(r,0.)
                    self.assertLessEqual(r,1.-FAST_RATE)
                    self.assertAlmostEqual(q*ticks,post*EXTRA_BUDGET_FRACTION)
                    self.assertLessEqual(r*fast,q+1e-16)

    def test_zero_and_invalid_input(self):
        self.assertEqual(clearance_fraction(.1,0.,10,1.)[0],0.)
        self.assertEqual(clearance_fraction(0.,.3,10,1.),(0.,0.))
        for args in ((-1,.1,1,1),(.1,-1,1,1),(.1,.2,True,1),(.1,.2,0,1),
                     (.1,.2,1,0),(math.inf,.1,1,1),(.1,math.nan,1,1)):
            with self.assertRaises(ValueError):
                clearance_fraction(*args)

    def test_plan_mandatory_and_exclusive(self):
        for mode,plan in (("selective_ff",None),("selective_ff",object()),("stock",object()),("autonomous_ff",object())):
            with self.assertRaises(RuntimeError):
                with aging_scope(self.owner(),mode,ticks=1,clearance_plan=plan):
                    self.fail("Invalid plan admitted")
            self.assertIsNone(current_aging_scope())

    def test_inactive_commit_noop(self):
        self.assertIsNone(commit_clearance(None,object()))

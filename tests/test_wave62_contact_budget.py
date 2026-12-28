"""Pure contracts for bounded physical quota and past-only residual agreement."""
import unittest
from types import SimpleNamespace
from ziwago.scco.replay_budget import release_with_lead,LEAD_FRACTION
from ziwago.scco.replay_pacing import released_mass
from ziwago.scco.fresh_replay import FreshReplay
from ziwago.scco.episodic_replay import PERSISTENT_MODE
from ziwago.organism.episodic_residual import agreement_alpha,ResidualBank,ARMS
from ziwago.organism.residual_learning import ResidualLearningSession


class Wave62Contracts(unittest.TestCase):
    def test_fixed_lead_is_monotone_and_never_raises_terminal_cap(self):
        previous=0.
        for cycle in range(1,7):
            r=release_with_lead(.2,cycle,6,mode="fixed_lead",applied=previous)
            self.assertGreater(r["released_cap"],previous)
            self.assertAlmostEqual(r["released_cap"],released_mass(.2,cycle,6)+(.2/6*.5 if cycle<6 else 0.))
            previous=r["released_cap"]
        self.assertEqual(previous,.2)

    def test_adaptive_lead_requires_actual_selected_headroom(self):
        def plan(preview): return release_with_lead(.2,3,6,mode="adaptive_lead",applied=.08,selected_preview=preview)
        self.assertEqual(plan(None)["reason"],"await_native_scan")
        self.assertEqual(plan(.015)["lead_l1"],0.)
        self.assertAlmostEqual(plan(.025)["lead_l1"],.005)
        self.assertAlmostEqual(plan(.1)["lead_l1"],.2/6*LEAD_FRACTION)
        self.assertEqual(release_with_lead(.2,6,6,mode="adaptive_lead",applied=.18,selected_preview=.5)["lead_l1"],0.)
        for preview in (-1.,float("nan"),True):
            with self.assertRaises(ValueError): plan(preview)

    def test_scope_modes_are_exclusive_and_adaptive_starts_at_equal_release(self):
        core=SimpleNamespace(chemistry=SimpleNamespace(tick=40,is_awake=True))
        params=dict(wave58=True,mass_cap=.2,pace_cycles=6,pace_cycle_ticks=8)
        a=FreshReplay(core,PERSISTENT_MODE,{},"wave57",{},lead_mode="adaptive_lead",contact_audit=True,**params)
        r=a.begin_cycle(1)
        self.assertEqual(r["released_cap"],.2/6)
        self.assertEqual(r["lead"]["reason"],"await_native_scan")
        with self.assertRaises(ValueError): FreshReplay(core,PERSISTENT_MODE,{},"wave57",{},lead_mode="fixed_lead",capacity_mode="strict",**params)
        with self.assertRaises(ValueError): FreshReplay(core,PERSISTENT_MODE,{},"wave57",{},lead_mode="adaptive_lead",wave58=True,mass_cap=.2)
        with self.assertRaises(ValueError): FreshReplay(core,PERSISTENT_MODE,{},"wave57",{},contact_audit=True,wave58=True)

    def test_agreement_dose_is_bounded_and_abstains_on_disagreement(self):
        self.assertEqual(agreement_alpha(.25,-.6),0.)
        self.assertEqual(agreement_alpha(.25,0.),0.)
        self.assertAlmostEqual(agreement_alpha(.25,.2),.05)
        self.assertEqual(agreement_alpha(.25,1.),.25)
        for alpha,cos in ((.26,.2),(.1,1.01),(.1,float("nan")),(-.1,.5),(True,.5)):
            with self.assertRaises(ValueError): agreement_alpha(alpha,cos)
        core=SimpleNamespace(); bank=ResidualBank(core); bank._sealed=True
        for arm in (ARMS[0],ARMS[2]):
            with self.assertRaises(ValueError): ResidualLearningSession(core,bank,arm,agreement_gate=True)
        self.assertTrue(ResidualLearningSession(core,bank,ARMS[1],agreement_gate=True).agreement_gate)


if __name__=="__main__": unittest.main()

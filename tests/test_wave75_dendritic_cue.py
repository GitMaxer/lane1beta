"""Pure Wave75 evidence and observational reachability checks."""
import math
import unittest
from ziwago.organism.cue_dendritic import history_gate,instant_shift
from tools.probes.cue_excitability import reachability


class DendriticContracts(unittest.TestCase):
    def test_native_history_signal(self):
        self.assertEqual(history_gate(-70.,-65.),0.)
        self.assertEqual(history_gate(-55.,-65.),.5)
        self.assertLess(history_gate(-60.,-65.),history_gate(-30.,-65.))
        with self.assertRaises(ValueError):history_gate(math.nan,-65.)

    def test_instant_saturation(self):
        self.assertEqual(instant_shift(0,4),0.)
        self.assertEqual(instant_shift(1,0),0.)
        self.assertLess(instant_shift(.1,2),instant_shift(.5,2))
        self.assertLess(instant_shift(1,100),1.)
        for s,d in ((math.nan,1),(1,-1),(1.001,1)):
            with self.assertRaises(ValueError):instant_shift(s,d)

    def test_passive_reachability_strict_and_no_imputation(self):
        q={"eligible":[True,True,True,True],"support_share":[.2,.3,0.,.5],
           "local_nominal":[.05,.05,0.,.1],"dendritic":{"reallocated_l1_mv":.2,
             "candidates":{"cue_instant":[.3,.3,0.,.3],"cue_dendritic":[.5,.1,0.,.3],
                           "cue_dendritic_diffuse":[.225]*4}}}
        r={"cue":q,"refr_open":[True]*4,"down":[False,False,False,True],"margin_mv":[-.3,-.05,-.2,-.01]}
        panel={"case":{"split":"train","wave69_threshold":{"positions":[{"rows":[r]}]}}}
        v=reachability(panel)["train"]
        self.assertEqual(v["supported_subthreshold"],2)
        self.assertEqual(v["wave74_nominal_reachable"],0)
        self.assertEqual(v["cue_instant_nominal_reachable"],1)
        self.assertEqual(v["cue_dendritic_nominal_reachable"],2)
        self.assertEqual(v["cue_dendritic_diffuse_nominal_reachable"],2)
        self.assertIsNone(reachability(panel)["protected"]["min_supported_gap_mv"])

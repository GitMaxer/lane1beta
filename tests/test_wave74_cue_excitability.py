"""Pure local cue, ownership and dose matching contracts."""
import math
import unittest
from types import SimpleNamespace as NS
from ziwago.organism.replay_excitability import local_shift,MAX_SHIFT_MV
from ziwago.organism.threshold_recall import threshold_scope,current_threshold_scope,modulate_threshold
from tools.probes.cue_excitability import compare_dose


class CueContracts(unittest.TestCase):
    def test_continuous_bounded_no_gap_or_target(self):
        def f(s,d,**kw):
            args=dict(energy=.8,awake=True,refractory_open=True,metabolic_open=True)
            args.update(kw)
            return local_shift(s,d,**args)
        self.assertEqual(f(0,2),0)
        self.assertEqual(f(1,0),0)
        self.assertAlmostEqual(f(.5,.25),MAX_SHIFT_MV*.25)
        self.assertLess(f(.9,.01),f(.9,5))
        self.assertLess(f(1,100),MAX_SHIFT_MV)
        for k,v in (("energy",.64),("awake",False),("refractory_open",False),("metabolic_open",False)):
            self.assertEqual(f(1,2,**{k:v}),0)
        for s,d in ((math.nan,1),(1,math.inf),(-.1,1),(1.01,1),(1,-1)):
            with self.assertRaises(ValueError):f(s,d)

    def test_cue_mode_requires_certified_readonly_owner(self):
        core=NS(_evaluation_depth=1,learning_enabled=False,life=NS(learning_enabled=False),
                moe_cortex=NS(columns=[NS(pyr=object())]))
        for mode,plan in (("cue_local",None),("cue_diffuse",object()),("observe",object()),("uniform_15",object())):
            with self.assertRaises(RuntimeError):
                with threshold_scope(core,mode,cue_plan=plan):pass
            self.assertIsNone(current_threshold_scope())
        x=object()
        self.assertIs(modulate_threshold(object(),x),x)

    def test_same_frame_not_imputed(self):
        def panel(nom,actual,tick=1):
            row=dict(tick=tick,column_id=0,shape=[1,2],
                     cue=dict(nominal_local_l1_mv=nom,actual_l1_mv=actual,stock_theta=[-50.,-50.],
                              support_share=[.5,0.]))
            return {"case":{"wave69_threshold":{"positions":[{"position":0,"prefix":[],"rows":[row]}]}}}
        matched=compare_dose(panel(.05,.049998),panel(.05,.049997))
        self.assertTrue(matched["all_common_represented_matched"])
        self.assertEqual(matched["positive_nominal_matched_rows"],1)
        self.assertFalse(compare_dose(panel(.05,.049998),panel(.06,.05))["all_common_nominal_matched"])
        missing=compare_dose(panel(.05,.049998),panel(.05,.049998,2))
        self.assertEqual(missing["common_rows"],0)
        self.assertFalse(missing["all_common_represented_matched"])

    def test_dose_match_nominal_and_representation_separate(self):
        def panel(d):
            return {"case":{"wave69_threshold":{"positions":[{"position":1,"prefix":[2],"rows":[
                {"tick":3,"column_id":1,"shape":[1,1],"cue":{"nominal_local_l1_mv":.1,
                    "actual_l1_mv":d,"stock_theta":[-50.],"support_share":[1.]}}]}]}}}
        c=compare_dose(panel(.099),panel(.05))
        self.assertTrue(c["all_common_nominal_matched"])
        self.assertFalse(c["all_common_represented_matched"])

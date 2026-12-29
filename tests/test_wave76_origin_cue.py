"""Pure Wave76 episode contrast, abstention and reporting contracts."""
import math
import unittest
from ziwago.organism.replay_origin_cue import contrast
from tools.probes.cue_excitability import summarize_origin
from ziwago.organism.threshold_recall import threshold_scope,current_threshold_scope
from types import SimpleNamespace as NS


class OriginCueContracts(unittest.TestCase):
    def test_confidence_has_no_answer_or_gap(self):
        self.assertEqual(contrast(0.,0.),0.)
        self.assertEqual(contrast(2.,2.),0.)
        self.assertEqual(contrast(2.,0.),1.)
        self.assertEqual(contrast(3.,1.5),.5)
        for a,b in ((1,2),(-1,0),(math.nan,0),(1,-1)):
            with self.assertRaises(ValueError):contrast(a,b)

    def test_origin_requires_owner_and_plan(self):
        core=NS(_evaluation_depth=1,learning_enabled=False,life=NS(learning_enabled=False),
                moe_cortex=NS(columns=[NS(pyr=object())]))
        for mode in ("cue_origin_pool","cue_origin_compete","cue_origin_matched"):
            with self.assertRaises(RuntimeError):
                with threshold_scope(core,mode):pass
            self.assertIsNone(current_threshold_scope())

    def test_report_counts_executed_not_only_aligned_rows(self):
        panel={"x":{"split":"train","wave69_threshold":{"positions":[],"cue_dose":{
                    "origin_rows":3,"origin_positive_samples":2,"origin_winner_samples":1,"origin_tie_samples":1}}}}
        summary=summarize_origin(panel)
        self.assertEqual(summary["train"]["origin_rows"],3)
        self.assertEqual(summary["train"]["origin_winner_samples"],1)
        self.assertEqual(summary["protected"]["cases"],0)

"""Pure scope, bounded gain and exact frame-alignment contracts."""
import unittest
from types import SimpleNamespace as NS
from ziwago.organism.threshold_recall import (gain_fraction,threshold_scope,current_threshold_scope,
    start_ff,associate_threshold,compare_threshold,BOUNDARIES)


def owner():
    return NS(_evaluation_depth=1,learning_enabled=False,life=NS(learning_enabled=False),
              moe_cortex=NS(columns=[NS(pyr=object())]))


class ThresholdContracts(unittest.TestCase):
    def test_gain_is_local_and_bounded(self):
        def g(mode,gap,**overrides):
            args=dict(refractory_open=True,metabolic_open=True,awake=True,energy=.8,positive_input=True)
            args.update(overrides)
            return gain_fraction(mode,gap,**args)
        self.assertAlmostEqual(g("proximal_15",4),.075)
        self.assertEqual(g("proximal_15",0),.15)
        self.assertEqual(g("proximal_15",8),0)
        self.assertEqual(g("proximal_15",-1),0)
        self.assertEqual(g("uniform_15",20),.15)
        self.assertEqual(g("observe",0),0)
        for k,v in (("refractory_open",False),("metabolic_open",False),("awake",False),("energy",.64),("positive_input",False)):
            self.assertEqual(g("proximal_15",1,**{k:v}),0)
            self.assertEqual(g("uniform_15",1,**{k:v}),0)

    def test_scope_and_noop_isolation(self):
        core=owner()
        x=object()
        self.assertIs(start_ff(object(),x,exclusive=False),x)
        with threshold_scope(core,"observe") as scope:
            self.assertIs(current_threshold_scope(),scope)
            self.assertIs(start_ff(object(),x,exclusive=False),x)
            with self.assertRaises(RuntimeError):
                with threshold_scope(core,"observe"):pass
        self.assertIsNone(current_threshold_scope())
        core.learning_enabled=True
        with self.assertRaises(RuntimeError):
            with threshold_scope(core,"proximal_15"):pass

    def test_ambiguous_frames_never_imputed(self):
        t=[{"position":0,"prefix":[],"physical":{"frames":[{"tick_id":3,"active_zones":[0,1]}]}}]
        r={"tick":3,"column_id":0,"added_l1":0.,"stock_l1":1.,"gain_cells":0}
        a=associate_threshold(t,[r,r],[0,1])
        self.assertEqual(a["counts"]["ambiguous"],1)
        self.assertEqual(a["counts"]["missing"],1)
        self.assertEqual(a["positions"][0]["rows"],[])

    def test_actual_supra_cross_and_spike_gate_are_distinct(self):
        def panel(margin,supra,spike):
            row={f:[0.,0.] for f in BOUNDARIES}
            row.update(tick=1,column_id=0,shape=[1,2],margin_mv=margin,supra=supra,spikes=spike,added_l1=0.)
            return {"case":{"split":"train","expected_ids":[[1]],"wave69_threshold":{"positions":[{"position":0,"prefix":[],"rows":[row]}]}}}
        x,y=panel([-1.,-.01],[False,False],[False,False]),panel([-.9,.01],[False,True],[False,False])
        c=compare_threshold(x,y)["counts"]
        self.assertEqual(c["matched_cells"],2)
        self.assertEqual(c["margin_changed_no_supra_cells"],1)
        self.assertEqual(c["supra_cross_up"],1)
        self.assertEqual(c["spike_gained"],0)

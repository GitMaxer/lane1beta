"""Pure control and evidence contracts; not native performance claims."""
import unittest
from ziwago.organism.physiological_stabilization import PhysiologicalStabilizer
from tools.probes.contextual_sequence import continuation_evidence, sequence_summary, _queue_delta, ARMS


def physical(**overrides):
    return {**{"phase":"awake","tick":8,"source_tick":7,"calcium":7.,"spike_count":0.,
               "cell_count":256,"atp_min":.91,"ado_max":.07,"energy_threshold":.25,
               "plastic":True,"chemistry_enabled":True}, **overrides}


class Wave54Contract(unittest.TestCase):
    def test_scoped_one_tick_ahp_pulse_and_cooldown(self):
        c = PhysiologicalStabilizer("ahp_feedback")
        ctx = {"ahp_block": .2, "gaba_tonic": .7}
        r = c.apply(ctx, **physical())
        self.assertTrue(r["applied"])
        self.assertEqual(ctx, {"ahp_block": .8, "gaba_tonic": .7})
        ctx = {"ahp_block": .2}
        self.assertEqual(c.apply(ctx, **physical(tick=9,source_tick=8))["reason"],"cooldown")
        self.assertEqual(ctx["ahp_block"],.2)
        self.assertTrue(c.apply(ctx, **physical(tick=10,source_tick=9))["applied"])

    def test_target_free_holds(self):
        for overrides, reason in (({"atp_min": .7}, "energy_hold"), ({"ado_max": .4},"energy_hold"),
            ({"spike_count": 10.},"activity_hold"), ({"calcium": 4.},"calcium_below_gate"),
            ({"source_tick": 6},"stale_observation"), ({"plastic": False},"nonplastic_or_chemistry_off"),
            ({"chemistry_enabled":False},"nonplastic_or_chemistry_off"), ({"phase":"nrem"},"nonplastic_or_chemistry_off")):
            with self.subTest(reason=reason, overrides=overrides):
                ctx = {"ahp_block": .2}
                row = PhysiologicalStabilizer("ahp_feedback").apply(ctx, **physical(**overrides))
                self.assertEqual(row["reason"],reason)
                self.assertFalse(row["applied"])
                self.assertEqual(ctx["ahp_block"],.2)

    def test_observer_and_native_already_relaxed(self):
        ctx = {}
        row = PhysiologicalStabilizer("observe").apply(ctx, **physical())
        self.assertEqual(row["reason"],"eligible")
        self.assertFalse(row["applied"])
        self.assertEqual(ctx,{})
        ctx = {"ahp_block":.9}
        row = PhysiologicalStabilizer("ahp_feedback").apply(ctx, **physical())
        self.assertEqual(row["reason"],"native_already_relaxed")
        self.assertEqual(ctx["ahp_block"],.9)

    def test_costed_pump_replaces_ahp_not_spikes_or_energy(self):
        ctx = {"ahp_block":.2}
        p = PhysiologicalStabilizer("calcium_feedback")
        row = p.apply(ctx, **physical(spike_count=64.))
        self.assertTrue(row["applied_pump"] and not row["applied_ahp"])
        self.assertEqual(ctx,{"ahp_block":.2,"scco_ca_scale":8.,"scco_ca_cost":4.})
        ctx = {"ahp_block":.2}
        self.assertEqual(p.apply(ctx, **physical(tick=9,source_tick=8,atp_min=.74))["reason"],"energy_hold")
        self.assertEqual(ctx,{"ahp_block":.2})
        with self.assertRaises(ValueError):
            p.apply({"scco_ca_scale":2.}, **physical(tick=10,source_tick=9))

    def test_invalid_real_observations(self):
        for bad in ({"calcium":float("nan")}, {"cell_count":0}, {"spike_count":257.}, {"spike_count":True}):
            with self.assertRaises(ValueError):
                PhysiologicalStabilizer("ahp_feedback").apply({}, **physical(**bad))

    def test_no_fake_sequence_success(self):
        row = {"surface_ids":[11,11,11], "decoder_ids":[11,11,11], "expected_ids":[[11,2,1]],
               "diagnostic":{"main_beam_entered":True,"generation_route":"beam_decoder","committed_native_eos":False}}
        a = continuation_evidence(row)
        self.assertEqual(a["prefix_length"],1)
        self.assertEqual(a["adjacent_repeats"],2)
        self.assertFalse(a["full_surface"])
        self.assertFalse(a["committed_eos"])
        b = continuation_evidence({**row,"surface_ids":[11,2,1],"decoder_ids":[11,2,1,31],
                                    "diagnostic":{**row["diagnostic"],"committed_native_eos":True}})
        self.assertEqual(b["prefix_length"],3)
        self.assertTrue(b["full_surface"] and b["committed_eos"])
        c = continuation_evidence({**row,"surface_ids":[],"decoder_ids":[]})
        self.assertFalse(c["available"])
        self.assertIsNone(c["prefix_length"])

    def test_replay_cohort_multiset(self):
        before=[("old",None),("old",None),("x","new/x"),("y","new/y")]
        after=[("old",None),("y","new/y")]
        d=_queue_delta(before,after,2)
        self.assertEqual(d["new_presentation_ids_removed"],["new/x"])
        self.assertEqual(d["old_rows_removed"],1)
        self.assertTrue(d["removal_reconciled_with_attempts"])
        self.assertFalse(_queue_delta(before,after,1)["removal_reconciled_with_attempts"])

    def test_factorial_independence(self):
        self.assertEqual(set(ARMS.values()),{(True,"observe"),(False,"observe"),(True,"ahp_feedback"),(False,"ahp_feedback"),(True,"calcium_feedback"),(False,"calcium_feedback")})

"""Wave59 pure policy contracts, not simulated quality measurements."""
import unittest
from ziwago.organism.transition_credit import TransitionPlan
from ziwago.organism.shared_interference import SharedInterferenceCredit
from ziwago.organism.context_reinstatement import prefix_gate
from ziwago.scco.replay_mass import bounded_capture_factor
from tools.probes.shared_interference import mass_match
from test_wave57_sequence_closure import receipt,contrast


class Wave59Contracts(unittest.TestCase):
    def setUp(self):
        self.plan=TransitionPlan({"a":[10,2,1],"b":[10,3,1],"c":[11,4,1]},31)

    def advance(self,c,prefix,target,pred,margin,*,scored=True):
        pos=len(prefix)
        r=c.control("a",prefix,target,pos,31,2.,pred,margin)
        return c.consume(r,receipt(target,pos,prefix,pred,loss=2. if scored else None),
            contrast(pred,r["requested_fraction"]) if scored and r["requested_fraction"] else {})

    def test_only_consumed_shared_interior_miss_enables_damping(self):
        c=SharedInterferenceCredit(self.plan,"shared_suppression")
        row=self.advance(c,[10],2,1,-.2,scored=False)
        self.assertTrue(row["shared_miss"])
        self.assertEqual(c.interference[1],0)
        self.assertFalse(self.advance(c,[10,2],1,1,.5)["shared_damped"])
        self.advance(c,[10],2,1,-.2)
        r=self.advance(c,[10,2],1,1,.5)
        self.assertEqual(r["prior_token_interference"],1)
        self.assertLess(r["gain_factor"],r["wave59_base_factor"])
        self.assertGreaterEqual(r["gain_factor"],.25)
        for pred,margin in ((1,.01),(31,-.1),(None,None)):
            r=self.advance(c,[10,2],1,pred,margin,scored=pred is not None)
            self.assertEqual(r["gain_factor"],r["wave59_base_factor"])
        r=self.advance(c,[10,2,1],31,31,.5)
        self.assertFalse(r["shared_damped"])

    def test_margin_credit_is_bounded_and_not_extra_contrast(self):
        for mode in ("closure_contrast","shared_suppression","shared_margin"):
            c=SharedInterferenceCredit(self.plan,mode)
            for _ in range(3):
                self.advance(c,[],10,10,.5)
                r=self.advance(c,[10],2,1,-.5)
                self.assertEqual(r["requested_fraction"],.5)
                self.assertEqual(r["gain_factor"],1.)
                self.advance(c,[10,2],1,1,.5)
                self.advance(c,[10,2,1],31,31,.5)
            for _ in range(5):
                self.advance(c,[10],2,1,-.5)
            r=self.advance(c,[10],2,2,.02)
            self.assertEqual(r["weak_distinct_restored"],mode=="shared_margin")
            self.assertEqual(r["requested_fraction"],0)
            self.assertLessEqual(r["gain_factor"],1.)
            self.assertFalse(self.advance(c,[10],2,2,.2)["weak_distinct_restored"])

    def test_prefix_gate_never_reads_suffix(self):
        class PastOnly:
            def __len__(self): return 3
            def __getitem__(self,s):
                if s!=slice(None,1,None): raise AssertionError("Future access")
                return [10]
        ctx={"trace_status":"unique","pole_idx":0,"resonance":1.0000001,"trace":PastOnly()}
        self.assertEqual(prefix_gate(ctx,[10],1,1),("eligible",.35))
        self.assertEqual(prefix_gate(ctx,[11],1,1),("prefix_mismatch",0.))
        self.assertEqual(prefix_gate(ctx,[],0,1),("onset",0.))
        for bad in ({"trace_status":"ambiguous"},{"resonance":.9849},{"pole_idx":-1},{"resonance":float("nan")}):
            self.assertEqual(prefix_gate({**ctx,**bad},[10],1,1)[1],0.)
        with self.assertRaises(ValueError): prefix_gate(ctx,[10],0,1)

    def test_mass_cap_handles_quantization_without_overshoot(self):
        def preview(f): return int(f*1000)/1000
        f,m=bounded_capture_factor(preview,.25,.1235)
        self.assertLessEqual(f,.25)
        self.assertEqual(m,.123)
        self.assertEqual(preview(f),m)
        self.assertEqual(bounded_capture_factor(preview,.1,.2),(.1,.1))
        self.assertEqual(bounded_capture_factor(preview,.1,0.)[1],0.)
        for bad in (-1.,float("nan")):
            with self.assertRaises(ValueError): bounded_capture_factor(preview,.1,bad)
        self.assertTrue(mass_match({"fresh_specific":{"applied_transfer_l1":.2},
                                   "fresh_persistent":{"applied_transfer_l1":.1999999}})["matched"])
        self.assertFalse(mass_match({"fresh_specific":{"applied_transfer_l1":.19},
                                    "fresh_persistent":{"applied_transfer_l1":.19}})["matched"])

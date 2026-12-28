import unittest
from dataclasses import asdict
import torch
from native_predictive_interoceptive_dynamics import InteroceptiveSession
from native_counterfactual_interoceptive_control import ControlSession
from test_native_recurrent_neurogenesis import owner
from test_native_adaptive_connectome_consolidation import trial


def sequence():
    return [trial(i,i//24 if i<48 else 2) for i in range(84)]


class NativeCounterfactual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_shadow_exact_wave56_native_parity(self):
        o=owner();a=InteroceptiveSession(o,"renewal_early");b=ControlSession(o,"control_shadow")
        for e in sequence():
            x=a.train(e);y=b.train(e)
            for k in ("uid","decision","feature","structure","witness","motifs","activity",
                      "store_sha256","after_sha256","tokens","pending_coverage","intero_early","intero_state"):
                self.assertEqual(x[k],y[k])
            d=y["control_decision"]
            if d:self.assertEqual(d["action"]=="early",bool(d["baseline"]))
        self.assertGreater(b.control_decisions,0);self.assertEqual(a.fast_edits,b.fast_edits)
        self.assertEqual(a.probe_ticks,b.probe_ticks);self.assertEqual(a.edits,b.edits)
        self.assertEqual(o.total_steps,0)
        b.budget.check()

    def test_actual_outcomes_settle_predecision_rates_and_preserve_contract(self):
        for mode in ("control_nominal","control_robust"):
            s=ControlSession(owner(),mode);decisions={}
            for e in sequence():
                before=s.global_rate.snapshot();q=s.train(e);d=q["control_decision"];z=q["control_settlement"]
                if d:
                    self.assertEqual(d["global_rate"],before)
                    self.assertEqual(d["cutoff"],q["episode_id"])
                    self.assertEqual(d["plan"]["tokens"],q["tokens"])
                    self.assertEqual(d["action"]=="early",d["plan"]["nominal_early" if mode=="control_nominal" else "robust_early"])
                    decisions[d["cutoff"]]=d
                    if d["action"]=="early":
                        self.assertEqual(q["structure"]["nomination"],d["nomination"])
                        self.assertGreaterEqual(len(q["structure"]["consensus"]),2)
                if z:
                    p=decisions.pop(z["cutoff"]);self.assertEqual(z["forecast"],p["plan"][z["action"]])
                    self.assertGreater(z["elapsed"],0)
                    r=q["structure"];self.assertEqual(z["actual_ticks"],r["actual_ticks"])
                    if r["verdict"]:
                        self.assertTrue(r["rollback"]);self.assertEqual(len(r["certificates"]),len(r["ids"]))
                        self.assertTrue(all(i>r["nomination"].cutoff for i in r["ids"]))
                    if z["accepted"]:
                        self.assertTrue(r["coverage"]["status"]=="covered")
                        self.assertGreaterEqual(r["coverage"]["hits"],s.growth.min_positive)
                s.budget.check()
            self.assertGreater(s.control_decisions,0)
            self.assertEqual(s.control_decisions,s.control_settled+s.control_censored+len(s.open_controls))
            self.assertEqual(s.control_early,s.fast_nominations)

    def test_blind_no_decision_or_edit(self):
        s=ControlSession(owner())
        for i in range(30):
            q=s.train(trial(i,i%3,False))
            self.assertEqual(q["uid"],-1);self.assertIsNone(q["control_decision"])
            self.assertIsNone(q["control_settlement"]);self.assertIsNone(q["structure"])
        self.assertEqual(s.edits,0);self.assertEqual(s.control_decisions,0);s.budget.check()

    def test_summary_retains_negative_scores(self):
        from audit_counterfactual_interoceptive_control import MODES,summarize
        rows=[dict(seed=i,regime="reuse",mode=m,metrics={"x":0.},costs={"x":1},
                   control={"all_realized":v,"all_scored":1},reasons={})
              for m in MODES for i,v in enumerate((-2.,1.))]
        result=summarize(rows)
        for m in MODES:self.assertEqual(result["reuse"][m]["control"],{"all_realized":-1.,"all_scored":2})

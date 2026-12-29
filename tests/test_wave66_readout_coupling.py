"""Pure observer contracts; no synthetic row treated as native evidence."""
import unittest
from ziwago.organism.readout_coupling import first_fault,compare_readouts,compact_readout


def token(pos,prefix,selected,*,event=True,argmax=None,score="score",input_hash="input"):
    return {"position":pos,"prefix":prefix,"event":event,"decision_status":"decoder_event_available",
            "decision":{"committed":selected is not None,"selected_token_id":selected},
            "argmax_id":selected if argmax is None else argmax,
            "input_sha256":input_hash,"score_sha256":score,
            "competition":None,"context":{"episodic_norm":0.},
            "physical":{"frames":[]},"features":{"mesh_winners":1}}


def case(rows,*,status="incorrect",response="x"):
    return {"split":"train","expected_ids":[[1,2]],"status":status,"response":response,"wave66_trace":rows}


class Wave66Contracts(unittest.TestCase):
    def test_localize_content_eos_and_silence(self):
        x=case([token(0,[],1),token(1,[1],9)])
        self.assertEqual(first_fault(x,9)["stage"],"premature_eos_argmax")
        x=case([token(0,[],1),token(1,[1],3)])
        self.assertEqual(first_fault(x,9)["stage"],"raw_mesh_wrong_content_argmax")
        x=case([token(0,[],1),token(1,[1],None,event=False,score=None)])
        self.assertEqual(first_fault(x,9)["stage"],"no_mesh_event")
        x=case([token(0,[],1),token(1,[1],3,argmax=2)])
        self.assertEqual(first_fault(x,9)["stage"],"search_diverged_from_correct_argmax")

    def test_closure_and_missing_evidence(self):
        x=case([token(0,[],1),token(1,[1],2),token(2,[1,2],9)],status="correct")
        self.assertEqual(first_fault(x,9)["stage"],"reference_closure_committed")
        self.assertEqual(first_fault(case(x["wave66_trace"][:2]),9)["stage"],"trace_ended_before_reference_closure")
        self.assertEqual(first_fault(case([token(0,[],1,score=None)]),9)["stage"],"missing_raw_score_evidence")
        self.assertEqual(first_fault(case([]),9)["stage"],"missing_native_trace")

    def test_only_actual_common_prefixes_compared(self):
        x=case([token(0,[],1),token(1,[1],2)])
        y=case([token(0,[],3,input_hash="changed",score="different"),token(1,[3],2)])
        r=compare_readouts({"a":x},{"a":y},9)
        c=r["counts"]
        self.assertEqual((c["common_prefixes"],c["intact_only_prefixes"],c["intervention_only_prefixes"]),(1,1,1))
        self.assertEqual(c["raw_score_different"],1)
        self.assertEqual(r["cases"]["a"]["first_observed_difference"]["first_observed_boundary"],"mesh_input")

    def test_eventless_is_not_equal_score_evidence(self):
        x=case([token(0,[],None,event=False,score=None)])
        y=case([token(0,[],1)])
        r=compare_readouts({"a":x},{"a":y},9)["counts"]
        self.assertEqual(r["raw_score_unavailable"],1)
        self.assertEqual(r.get("raw_score_comparable",0),0)
        self.assertEqual(r["event_different"],1)

    def test_duplicate_prefix_and_unmatched_case_rejected(self):
        t=token(0,[],1)
        with self.assertRaises(ValueError): compare_readouts({"a":case([t,t])},{"a":case([t])},9)
        with self.assertRaises(ValueError): compare_readouts({"a":case([t])},{"b":case([t])},9)

    def test_passive_capture_does_not_invent_event_or_scores(self):
        r=compact_readout({"token_evidence_trace":[{"position":0,"prefix":[]} ]})[0]
        self.assertIsNone(r["event"])
        self.assertIsNone(r["score_sha256"])
        self.assertIsNone(r["physical"]["frames"])

"""Run PHASE_AUDIT_DIR=/path/to/audits python -m unittest -v test_audit_phase."""
import copy
import os
from pathlib import Path
import tempfile
import unittest
from audit_phase import audit, classify, load_pinned, EOS

def row(first, event=True, exact=False, eos=True, tag="final-B"):
    return {"first":first,"first_eventful":event,"exact":exact,"learned_eos":eos,
            "tag":tag, "expected":None if tag=="negative" else [20,EOS]}

class ClassifierTests(unittest.TestCase):
    def test_exact(self): self.assertEqual(classify(row(20,exact=True),{10},{20}),"exact")
    def test_incomplete(self): self.assertEqual(classify(row(20,eos=False),{10},{20}),"correct_first_incomplete")
    def test_wrong_old(self): self.assertEqual(classify(row(10),{10},{20}),"wrong_old_label_then_eos")
    def test_wrong_new(self): self.assertEqual(classify(row(21),{10},{20,21}),"wrong_new_label_then_eos")
    def test_unavailable(self): self.assertEqual(classify(row(None,event=False,eos=False),{10},{20}),"unavailable")
    def test_eos(self): self.assertEqual(classify(row(EOS),{10},{20}),"immediate_eos")
    def test_inconsistent(self):
        for r in [row(None,event=False),row(10,exact=True),row(EOS,event=False),row(EOS,eos=False)]:
            with self.assertRaises(ValueError):classify(r,{10},{20})
    def test_unknown_emission(self): self.assertEqual(classify(row(10,exact=None,tag="negative"),{10},{20}),"unsupported_content_first")

@unittest.skipUnless(os.environ.get("PHASE_AUDIT_DIR"),"set exact audit source directory")
class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(os.environ["PHASE_AUDIT_DIR"])
        cls.a=load_pinned(p/"audit-3679.json")
        cls.b=load_pinned(p/"audit-3681.json")
    def test_independent_results(self):
        a,b=audit(self.a),audit(self.b)
        self.assertEqual(a["arms"]["phase_capped"]["panels"]["final-B"]["all"],{"exact":12,"wrong_old_label_then_eos":12})
        self.assertEqual(b["arms"]["phase_capped"]["panels"]["final-B"]["all"],{"immediate_eos":3,"wrong_old_label_then_eos":21})
        self.assertEqual(b["arms"]["phase_capped"]["panels"]["negative"]["all"],{"unsupported_content_first":3})
        self.assertFalse(any(arm["strict_behavioral_joint"] for result in (a,b) for arm in result["arms"].values()))
    def test_duplicate_refusal(self):
        d=copy.deepcopy(self.b)
        d["arms"]["phase_capped"]["case_results"].append(d["arms"]["phase_capped"]["case_results"][0])
        with self.assertRaisesRegex(ValueError,"duplicate"):audit(d)
    def test_wrong_owner_refusal(self):
        d=copy.deepcopy(self.b)
        d["arms"]["phase_capped"]["case_results"][0]["owner"]="x"
        with self.assertRaisesRegex(ValueError,"owner"):audit(d)
    def test_changed_dose_refusal(self):
        d=copy.deepcopy(self.b)
        a=d["arms"]["phase_capped"]
        a["actual"]["STOP"]-=1e-3
        a["terminal"]["dose_per_phase"]["STOP"]-=1e-3
        a["terminal"]["dose_total"]-=1e-3
        with self.assertRaisesRegex(ValueError,"unmatched"):audit(d)
    def test_no_owner_restoration(self):
        d=copy.deepcopy(self.b);d["terminal"]["exact_same_owner"]=False
        with self.assertRaisesRegex(ValueError,"unqualified"):audit(d)
    def test_changed_held_baseline_refusal(self):
        d=copy.deepcopy(self.b);d["baseline"]["B-before-B"]["cases"][0]["exact"]=True
        with self.assertRaisesRegex(ValueError,"baseline"):audit(d)
    def test_corrupted_pinned_bytes(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"bad.json";p.write_text('{"seed":3681}')
            with self.assertRaisesRegex(ValueError,"hash mismatch"):load_pinned(p)

if __name__=="__main__":unittest.main()

"""Regression tests for detached P9 stricter companion, original donor unchanged."""
import copy,unittest
from test_qualification import study,row
from qualification import evaluate
from qualification_strict import evaluate_strict
def check(s):
 return evaluate_strict(s,adapter_verified=True)["comparisons"][0]
class StrictTests(unittest.TestCase):
 def test_original_all_pass_stays_research_only(self):
  z=check(study());self.assertEqual(z["verdict"],"RESEARCH_GATE_PASS");self.assertFalse(z["release_permitted"])
 def test_old_target_disappears_present_key(self):
  d=study();d["arms"]["candidate"]["old_pre"].append(row("prior-extra"));d["arms"]["candidate"]["old_post"].append(row("prior-extra",None,got=(99,50256)))
  self.assertEqual(evaluate(d,adapter_verified=True)["comparisons"][0]["verdict"],"RESEARCH_GATE_PASS")
  z=check(d);self.assertEqual(z["tests"]["strict/candidate_old_targets_and_answers"],"MISSING");self.assertEqual(z["verdict"],"NOT_QUALIFIED")
 def test_incomplete_control_not_restored(self):
  d=study();a=d["arms"]["stock"];a["complete"]=False;a["restored"]=False;a["post"][0]["join"]=None
  self.assertEqual(evaluate(d,adapter_verified=True)["comparisons"][0]["verdict"],"RESEARCH_GATE_PASS")
  z=check(d);self.assertEqual(z["tests"]["strict/stock/complete"],"FAIL");self.assertEqual(z["tests"]["strict/stock/restored"],"FAIL");self.assertEqual(z["tests"]["strict/stock/post_typed_joins"],"MISSING");self.assertEqual(z["verdict"],"NOT_QUALIFIED")
 def test_control_teacher_authority_missing(self):
  d=study();d["arms"]["stock"]["teacher_authority_absent"]=False
  z=check(d);self.assertEqual(z["tests"]["strict/stock/teacher_authority_absent"],"FAIL");self.assertEqual(z["verdict"],"NOT_QUALIFIED")
 def test_truthy_not_typed_evidence(self):
  d=study();d["arms"]["sham"]["post"][0]["join"]["score"]="claimed"
  z=check(d);self.assertEqual(z["tests"]["strict/sham/post_typed_joins"],"FAIL");self.assertEqual(z["verdict"],"NOT_QUALIFIED")
 def test_control_missing_pre_source(self):
  d=study();d["arms"]["sham"]["pre"].pop()
  z=check(d);self.assertEqual(z["tests"]["strict/sham/pre_source_cohort"],"FAIL");self.assertEqual(z["verdict"],"NOT_QUALIFIED")
 def test_control_same_key_target_missing(self):
  d=study();d["arms"]["sham"]["pre"][0]=row("x",None,got=(30,31,50256))
  z=check(d);self.assertEqual(z["tests"]["strict/sham/pre_source_cohort"],"FAIL");self.assertEqual(z["verdict"],"NOT_QUALIFIED")
 def test_direct_evidence_missing_score(self):
  d=study();d["direct_evidence"]["acquired"][0]["join"]["score"]="claimed"
  z=check(d);self.assertEqual(z["tests"]["strict/direct_acquired_typed_joins"],"FAIL");self.assertEqual(z["verdict"],"NOT_QUALIFIED")
 def test_invalid_expected_and_identity(self):
  d=study();d["arms"]["candidate"]["pre"][0]["expected"]=[-3,50256]
  with self.assertRaises(ValueError):check(d)
  d=study()
  for a in d["arms"].values():a["identity"]["start_owner"]="not-a-digest"
  z=check(d);self.assertEqual(z["tests"]["strict/candidate_identity"],"FAIL");self.assertEqual(z["verdict"],"NOT_QUALIFIED")
 def test_no_upgrade_and_untrusted(self):
  d=study();d["arms"]["sham"]["post"]=copy.deepcopy(d["arms"]["candidate"]["post"])
  z=check(d);self.assertEqual(z["verdict"],"NOT_QUALIFIED")
  self.assertEqual(evaluate_strict(study())["comparisons"][0]["verdict"],"NOT_QUALIFIED")
 def test_bound_and_lost_target_stays_blocked(self):
  d=study();d["arms"]["candidate"]["pre"][0]["expected"]=[1]*129
  with self.assertRaises(ValueError):check(d)
  d=study();d["arms"]["candidate"]["old_post"].pop()
  z=check(d);self.assertEqual(z["tests"]["strict/candidate_old_targets_and_answers"],"MISSING");self.assertEqual(z["verdict"],"NOT_QUALIFIED")
if __name__=="__main__":unittest.main(verbosity=2)

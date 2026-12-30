import copy,unittest
from test_qualification import study,row
from qualification import evaluate,sha,canonical
from qualification_strict import evaluate_strict
from qualification_strict_v2 import evaluate_strict_v2
def fixture():
 d=study()
 for a in d['arms'].values():a['identity']['dataset_sha']=sha(canonical(sorted((r['source'],r['split'],r['expected'])for r in a['post'])))
 return d
def verdict(d,fn):return fn(d,adapter_verified=True)['comparisons'][0]
class V2Tests(unittest.TestCase):
 def test_original_disappearing_target(self):
  d=fixture();d['arms']['candidate']['old_pre'].append(row('old-extra'));d['arms']['candidate']['old_post'].append(row('old-extra',None,got=(99,50256)))
  self.assertEqual(verdict(d,evaluate)['verdict'],'RESEARCH_GATE_PASS');self.assertEqual(verdict(d,evaluate_strict_v2)['verdict'],'NOT_QUALIFIED')
 def test_original_incomplete_control(self):
  d=fixture();a=d['arms']['stock'];a['complete']=False;a['restored']=False;a['post'][0]['join']=None
  self.assertEqual(verdict(d,evaluate)['verdict'],'RESEARCH_GATE_PASS');self.assertEqual(verdict(d,evaluate_strict_v2)['verdict'],'NOT_QUALIFIED')
 def test_non_numeric_auxiliary_dose(self):
  d=fixture()
  for a in d['arms'].values():a['dose']['auxiliary']['encoder']='claimed'
  self.assertEqual(verdict(d,evaluate_strict)['verdict'],'RESEARCH_GATE_PASS');z=verdict(d,evaluate_strict_v2);self.assertEqual(z['tests']['p13/candidate/typed_dose'],'FAIL');self.assertEqual(z['verdict'],'NOT_QUALIFIED')
 def test_bool_conflict_count(self):
  d=fixture();d['arms']['candidate']['source_conflicts']=False
  self.assertEqual(verdict(d,evaluate_strict)['verdict'],'RESEARCH_GATE_PASS');z=verdict(d,evaluate_strict_v2);self.assertEqual(z['tests']['p13/candidate/typed_source_conflict_count'],'FAIL');self.assertEqual(z['verdict'],'NOT_QUALIFIED')
 def test_integer_exact_flag(self):
  d=fixture();d['arms']['candidate']['post'][0]['reported_exact']=1
  self.assertEqual(verdict(d,evaluate_strict)['verdict'],'RESEARCH_GATE_PASS');z=verdict(d,evaluate_strict_v2);self.assertEqual(z['tests']['p13/candidate/post_typed_observations'],'FAIL');self.assertEqual(z['verdict'],'NOT_QUALIFIED')
 def test_placeholder_dataset_sha(self):
  d=study();self.assertEqual(verdict(d,evaluate_strict)['verdict'],'RESEARCH_GATE_PASS');z=verdict(d,evaluate_strict_v2);self.assertEqual(z['tests']['p13/candidate/dataset_digest_matches_exact_post_cohort'],'FAIL');self.assertEqual(z['verdict'],'NOT_QUALIFIED')
 def test_actual_valid_typed_synthetic_gate(self):
  d=fixture();z=verdict(d,evaluate_strict_v2);self.assertEqual(z['verdict'],'RESEARCH_GATE_PASS',z['tests']);self.assertFalse(z['release_permitted'])
 def test_unverified_adapter_blocks(self):
  z=evaluate_strict_v2(fixture())['comparisons'][0];self.assertEqual(z['verdict'],'NOT_QUALIFIED')
if __name__=='__main__':unittest.main()

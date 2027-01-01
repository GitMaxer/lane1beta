import json,unittest
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y485.online import digest
r=json.loads((Path(__file__).parent/'archive.json').read_text())
class Tests(unittest.TestCase):
 def test_original_actual_negative_denominator(self):
  self.assertEqual(r['sha'],digest({k:v for k,v in r.items() if k!='sha'}));self.assertEqual(r['existing_owners'],[28501,28503,28507]);self.assertEqual(r['fresh_prospective_reserved'],[28531,28533,28537]);self.assertEqual(r['totals'],dict(qualified_candidates=14,qualified_horizon_lower_impossible=0,groups=34,evaluated_candidates=25,equal_progress_alternatives=0,tonic_eligible_alternatives=0,next_dominators=0,new_progress_baseline_diff=0,resource_changes=0,actual_ledger_ticks=34));self.assertEqual(r['refusal_reasons'],{'less_maximal_factual_progress':6})
 def test_original_complete_not_counterfactual(self):
  self.assertTrue(all(o['actual_original_final_ledger']['complete'] and o['actual_original_final_ledger']['spent']==o['actual_original_final_ledger']['nominal'] and o['one_step_details']==[] for o in r['owners']));self.assertEqual(r['status'],'no_observed_resource_alternative');self.assertEqual(r['additional_ticks'],0);self.assertFalse(r['counterfactual_sequence_authority']);self.assertFalse(r['energy_authority'])
if __name__=='__main__':unittest.main()

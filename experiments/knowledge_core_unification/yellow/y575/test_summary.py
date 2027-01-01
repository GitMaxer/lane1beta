import unittest,json
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y485.online import digest
r=json.loads((Path(__file__).parent/'summary.json').read_text())
class Tests(unittest.TestCase):
 def test_fixed_actual_denominators(self):
  self.assertEqual(r['sha'],digest({k:v for k,v in r.items() if k!='sha'}));self.assertEqual(r['fixed_seeds'],[28461,28463,28467]);t=r['totals'];self.assertEqual(t['physical_ticks'],1388);self.assertEqual(t['training_ticks'],168);self.assertEqual(t['speech_attempts'],94);self.assertEqual(t['score_rows'],258);self.assertEqual(t['unreported_ticks']+t['unreported_attempts']+t['speculative_ticks'],0)
 def test_qualification_and_controls(self):
  t=r['totals'];self.assertEqual(t['qualified_owners'],3);self.assertEqual(t['initial_A_completed'],6);self.assertEqual(t['final_fit_completed'],12)
  self.assertEqual([t['held'][k]['completed'] for k in ('A','B','C','S')],[6,0,12,6]);self.assertEqual(t['held']['C']['old'],6);self.assertEqual(t['held']['C']['new'],6);self.assertEqual(t['held']['C']['earned_eos'],12)
 def test_actual_fit_lineage_and_preservation(self):
  for o in r['owners']:
   self.assertEqual(o['actual_fit_lineage_rows'],12);self.assertTrue(o['qualified_held'] and o['chart_preservation'] and o['B_rest_rollback_exact']);self.assertTrue(o['represented_sham_mask']['equal']);self.assertGreaterEqual(o['preserved_actual_margin'],.02);self.assertLessEqual(o['norm'],o['cap']+1e-8)
  t=r['totals'];self.assertEqual(t['unique_actual_fit_rows'],36);self.assertEqual(t['actual_fit_corrective_content'],7);self.assertEqual(t['actual_fit_corrective_eos'],0);self.assertEqual(t['actual_fit_first_earned_eos'],12);self.assertEqual(t['zero_tick_route_refusals'],24);self.assertFalse(r['production_activation'])
if __name__=='__main__':unittest.main()

import json,unittest
from pathlib import Path
ROOT=Path(__file__).parent
class Summary(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.x=json.loads((ROOT/'metrics.json').read_text())
 def test_actual_match(self):
  x=self.x;self.assertEqual(x['actual_full_vocab_score_rows'],10);self.assertEqual(x['matched_old_cases'],2);self.assertEqual(len(x['score_receipts_sha']),64);self.assertTrue(x['all_Brest_first_rows_Astar_Bstar_byte_exact'] and x['all_old_source_h_chart_retained'] and x['VSA_encoder_pin_A_B_exact'])
 def test_post_chart_geometry(self):
  x=self.x;g=x['actual_old_case_geometry'];self.assertEqual(x['first_rows_Arest_geometry']['rank'],2);self.assertEqual(x['first_rows_Brest_geometry']['rank'],2);self.assertTrue(all(v['feature']['l2']>1.0 and v['typed_mixed_pole']['l2']<3e-8 for v in g));self.assertTrue(all(v>.48 for v in x['A_repair_evidence_span_at_Brest']['residual_fraction']));self.assertTrue(all(v['mesh_events_Astar_rest']==98 and v['mesh_events_Brest_Astar']==124 for v in g))
 def test_projector_actual_margins_and_boundary(self):
  x=self.x
  for r in x['actual_old_case_geometry']:
   m=r['actual_scores'];self.assertGreater(m['Astar_rest_Astar']['shared_margin'],0);self.assertLess(m['Brest_Astar']['shared_margin'],0);self.assertGreater(m['Brest_Bstar']['shared_margin'],0);self.assertTrue(r['B_rest_first_row_same_Astar_Bstar'])
  self.assertFalse(x['other_nonprojector_SLL_matrix_pins_available'] or x['physiology_snapshot_pins_available'])
 def test_compact(self):
  s=json.dumps(self.x);self.assertNotIn('"full_score_sha"',s);self.assertNotIn('"decision_ids"',s);self.assertNotIn('"output"',s)

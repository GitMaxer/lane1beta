import json,unittest
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y485.online import digest
r=json.loads((Path(__file__).parent/'archive.json').read_text())
class Tests(unittest.TestCase):
 def test_original_scoped_archive_counts(self):
  self.assertEqual(r['sha'],digest({k:v for k,v in r.items() if k!='sha'}));t=r['totals'];self.assertEqual((t['owners'],t['actual_groups'],t['no_requested_facts'],t['positive_requested_groups'],t['complete_searches'],t['unknown_searches']),(6,43,29,14,14,0));self.assertEqual((t['feasible_signatures'],t['distinct_feasible_signatures'],t['zone_changed_feasible_signatures'],t['same_batch_zone_changed_signatures'],t['built_feasible_plans']),(27,13,13,11,35));self.assertEqual((t['groups_zone_alternative'],t['groups_same_batch_zone_alternative'],t['nonempty_prefix_groups']),(12,11,11))
 def test_no_native_or_selection_authority(self):
  self.assertEqual(r['additional_ticks'],0);self.assertFalse(r['physical_authority']);self.assertFalse(r['energy_authority']);self.assertFalse(r['production_activation']);self.assertTrue(all(not p['physical_authority'] for o in r['owners'] for p in o['panels']))
if __name__=='__main__':unittest.main()

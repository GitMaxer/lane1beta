import json,unittest
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y485.online import digest
r=json.loads((Path(__file__).parent/'summary.json').read_text())
class Tests(unittest.TestCase):
 def test_fixed_native_denominators(self):
  self.assertEqual(r['sha'],digest({k:v for k,v in r.items() if k!='sha'}));self.assertEqual(r['fixed_seeds'],[28501,28503,28507]);t=r['totals'];self.assertEqual((t['committed'],t['speculative'],t['prep']),(248,136,180));self.assertEqual(t['common_ticks'],34);self.assertEqual(t['complete_nominal_mass_routes'],6);self.assertEqual(t['exact_committed_branch_ledger_ticks'],68)
 def test_negative_pareto_and_full_fields(self):
  self.assertEqual(r['status'],'strict_no_resource_opportunity');t=r['totals']
  for a in ('baseline_lex','resource_pareto'):
   v=t['arms'][a];self.assertEqual((v['committed'],v['speculative'],v['field_qualified'],v['observed'],v['required'],v['tonic_units']),(34,68,3,47,47,1288));self.assertEqual(v['exact_dose_ties']+v['dominators']+v['actual_resource_selection_changes'],0);self.assertEqual(v['counts']['selected_exact'],34)
  self.assertTrue(all(o['matched_prefix']['identical_trajectory'] for o in r['owners']));self.assertFalse(r['energy_authority'])
 def test_observed_next_model_inputs_not_energy(self):
  d=r['totals']['distinct_current_candidate_diagnostic'];self.assertEqual(d,dict(groups=34,subsets=25,qualified=14,stock_active_observations=34,same_immediate_atp_ado_applied_load=34,next_tick_load_changed=34,next_tick_calcium_changed=11));self.assertEqual(r['additional_audit_ticks'],0);self.assertFalse(r['production_activation'])
if __name__=='__main__':unittest.main()

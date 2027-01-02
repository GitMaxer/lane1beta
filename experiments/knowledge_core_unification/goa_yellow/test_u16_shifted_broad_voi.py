import gzip,json,unittest
from pathlib import Path
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parent))
try:
    from benchmark_u16_shifted_broad_voi import summarize,N,BASE
    from benchmark_u16_switch_cohort import freeze
    from benchmark_u16_tight_reach_voi import choose,policy
    from frozen_voi_shadow import suggest,load_frozen
finally:
    _sys.path.pop(0)
HERE=Path(__file__).parent
class Broad(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  with gzip.open(HERE/'U16_SHIFTED_BROAD_VOI_RESULTS.json.gz','rt') as f:cls.d=json.load(f)
  cls.champ,cls.tab=freeze(HERE/'U16_FROZEN_SWITCH_POLICY.json')
  cls.raw=load_frozen(HERE/'U16_FROZEN_SWITCH_POLICY.json')
 def test_fixed_inventory_and_actual_selected_subset(self):
  rs=self.d['rows'];self.assertEqual(len(rs),N);self.assertEqual(sum(r['oracle_subset'] for r in rs),192)
  n=0
  for i,r in enumerate(rs):
   self.assertEqual(r['seed'],BASE+i*13);self.assertEqual(r['oracle_subset'],i%4==0)
   self.assertTrue(r['eligible']);self.assertEqual(r['bound_errors'],[])
   a,sw=policy(r,self.champ,self.tab);self.assertEqual((r['policy_action'],r['switched']),(a,sw))
   z=suggest(tuple(x['features'] for x in r['actions']),self.raw);self.assertEqual((z.suggested_index,z.switched),(a,sw))
   acts=[j for j,x in enumerate(r['actions']) if 'gain' in x];n+=len(acts)
   want=list(range(len(r['actions']))) if r['oracle_subset'] else sorted(set(r['selected_before_outcome'].values())-{None})
   self.assertEqual(acts,want)
  self.assertEqual(n,1855)
 def test_exact_risk_and_strict_subgroup_veto(self):
  s=summarize(self.d['rows'],self.champ,self.tab);self.assertEqual(s,self.d['summary'])
  self.assertEqual(s['risk']['switched_owners'],59);self.assertEqual(s['risk']['switched_loss_owners'],0)
  self.assertLessEqual(s['risk']['loss_upper'],.20);self.assertEqual(s['learn_vs_static'][self.champ]['gain'],38)
  self.assertEqual(s['learn_vs_static']['completion']['group_loss'],{'guarded_shared':[202,201]})
  self.assertFalse(s['diagnostic_gate_pass']);self.assertFalse(self.d['production_admitted']);self.assertTrue(self.d['previous_cal_veto_preserved'])
 def test_localized_failure_is_abstention_not_switch(self):
  r=next(r for r in self.d['rows'] if r['seed']==759031)
  self.assertFalse(r['switched']);self.assertEqual(r['policy_action'],r['champion_action'])
  self.assertEqual(r['actions'][r['policy_action']]['features']['upper'],0)
  i=choose(r,'completion');self.assertEqual(r['actions'][i]['gain'],1)
if __name__=='__main__':unittest.main()

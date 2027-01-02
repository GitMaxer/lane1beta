import gzip,json,unittest
from pathlib import Path
from collections import defaultdict
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parent))
try:
    from benchmark_u16_zero_filter_voi import summarize,N,BASE
    from benchmark_u16_switch_cohort import freeze
    from frozen_voi_shadow import load_frozen
    from frozen_voi_zero_filter_shadow import suggest_filtered
finally:
    _sys.path.pop(0)
HERE=Path(__file__).parent
class ZeroFilter(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  with gzip.open(HERE/'U16_ZERO_FILTER_VOI_RESULTS.json.gz','rt') as f:cls.d=json.load(f)
  cls.raw=load_frozen(HERE/'U16_FROZEN_SWITCH_POLICY.json')
 def test_actual_bounds_fees_and_exact_advisory_choices(self):
  n=0
  for i,r in enumerate(self.d['rows']):
   self.assertEqual(r['seed'],BASE+i*13);self.assertTrue(r['eligible']);self.assertEqual(r['bound_errors'],[])
   f=tuple(a['features'] for a in r['actions']);fs=suggest_filtered(f,self.raw);fl=suggest_filtered(f,self.raw,learn=True)
   self.assertEqual((fs.suggested_index,fl.suggested_index,fl.switched),(r['choices_before_outcome']['filter_static'],r['choices_before_outcome']['filter_learn'],r['filtered_switch']))
   self.assertLessEqual(r['cheap_fee']+r['rich_fee']+r['bound_fee']+r['model_fee']+len(f),512)
   for a in r['actions']:
    n+=1;self.assertLessEqual(a['features']['guaranteed'],a['gain']);self.assertLessEqual(a['gain'],a['features']['upper'])
  self.assertEqual(n,2304)
 def test_strict_gate_and_no_production(self):
  s=summarize(self.d['rows'],self.d['champion']);self.assertEqual(s,self.d['summary'])
  self.assertTrue(s['strict_diagnostic_gate']);self.assertEqual(s['filter_learner_vs_all']['filter_static']['gain'],29)
  self.assertEqual(s['risk']['switched_owners'],60);self.assertEqual(s['risk']['switched_loss_owners'],0)
  self.assertLessEqual(s['risk']['loss_upper'],.20);self.assertFalse(self.d['production_admitted']);self.assertTrue(self.d['previous_gates_preserved'])
  self.assertEqual(s['filters']['positive_upper_replacement_zero_actual_gain'],3);self.assertEqual(s['filters']['oracle_no_action'],136)
 def test_finite_observation_equivalence_ceiling(self):
  gs=defaultdict(list)
  for r in self.d['rows']:
   key=tuple(tuple(sorted(a['features'].items())) for a in r['actions'])
   gs[key].append([0]+[a['gain'] for a in r['actions']])
  best=oracle=conflict=owners=0
  for z in gs.values():
   best+=max(sum(x[i] for x in z) for i in range(len(z[0])));oracle+=sum(max(x) for x in z)
   if not set.intersection(*[{i for i,v in enumerate(x) if v==max(x)} for x in z]):conflict+=1;owners+=len(z)
  self.assertEqual((len(gs),best,oracle,conflict,owners),(76,600,632,6,186))
if __name__=='__main__':unittest.main()

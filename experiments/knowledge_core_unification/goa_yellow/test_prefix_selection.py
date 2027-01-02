"""Frozen actual panel paired-oracle, cost and leakage-boundary checks."""
import unittest
from pathlib import Path
try:
    from .benchmark_prefix_selection import CAPS,MODES,SPLITS,FAMILIES,controls,freeze_static,delta,support,flat
except ImportError:
    from benchmark_prefix_selection import CAPS,MODES,SPLITS,FAMILIES,controls,freeze_static,delta,support,flat
try:
    from .summarize_prefix_narrow_control import read,summarize
except ImportError:
    from summarize_prefix_narrow_control import read,summarize
HERE=Path(__file__).parent
class Panel(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.p=read(HERE/'PREFIX_SELECTION_RESULTS.json.gz');cls.n=read(HERE/'PREFIX_NARROW_CONTROL_RESULTS.json.gz')
 def test_world_group_separation_caps_and_certificate(self):
  seeds=set()
  for part,rs in self.p['parts'].items():
   self.assertEqual(len(rs),32)
   self.assertEqual({r['family'] for r in rs},set(FAMILIES))
   for r in rs:
    self.assertNotIn(r['seed'],seeds);seeds.add(r['seed'])
    for c in CAPS:
     for m in MODES:
      for f,fee in [('free',0),('rule',r['fee']+1),('learn',r['fee']+5)]:
       t=r['trials'][str(c)][m][f]
       self.assertLessEqual(t[1],c);self.assertGreaterEqual(t[1],fee)
       if t[0]:self.assertEqual(t[2],r['expected_status'])
  self.assertEqual(len(seeds),128)
 def test_untuned_static_and_negative_opportunity_gate(self):
  static=freeze_static(self.p['parts']['fit']);self.assertEqual(static,{int(k):v for k,v in self.p['static'].items()})
  for part,rs in self.p['parts'].items():
   z=controls(rs,static);d=delta(z['fixed_cap'],z['oracle_free'])
   self.assertEqual(d['gain'],0);self.assertFalse(support(d))
  self.assertFalse(self.p['try_model']);self.assertIsNone(self.p['model']);self.assertFalse(self.p['gate_pass'])
 def test_stronger_narrow_augmented_ceiling(self):
  a=summarize(self.p,self.n);self.assertEqual(a,read(HERE/'PREFIX_NARROW_AUGMENTED_SUMMARY.json'))
  for part in a:
   d=a[part]['free']['oracle_delta_fixed'];self.assertEqual(d['gain'],0);self.assertLess(d['saving'],.05)
   self.assertLess(a[part]['learn']['oracle_delta_fixed']['net'],0)
if __name__=='__main__':unittest.main()

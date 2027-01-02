"""Pure detached suggestion parity and strict feature/policy bounds."""
import gzip,json,unittest
from pathlib import Path
from dataclasses import replace
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parent))
try:
    from frozen_voi_shadow import load_frozen,suggest,ShadowSuggestion
    from benchmark_u16_switch_cohort import freeze
    from benchmark_u16_tight_reach_voi import policy,choose
finally:
    _sys.path.pop(0)
HERE=Path(__file__).parent
class Detached(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.raw=load_frozen(HERE/'U16_FROZEN_SWITCH_POLICY.json');cls.champ,cls.tab=freeze(HERE/'U16_FROZEN_SWITCH_POLICY.json')
  with gzip.open(HERE/'U16_SWITCH_COHORT_RESULTS.json.gz','rt') as f:cls.d=json.load(f)
 def test_exact_frozen_visible_parity(self):
  n=0
  for r in self.d['cohort']+self.d['broad']:
   if not r['eligible']:continue
   features=tuple(x['features'] for x in r['actions']);a,sw=policy(r,self.champ,self.tab)
   z=suggest(features,self.raw)
   self.assertEqual((z.baseline_index,z.suggested_index,z.switched,z.inference_work),(choose(r,self.champ),a,sw,r['model_fee']))
   self.assertFalse(any((z.authoritative_current_view,z.hkb_write_permitted,z.execution_permitted,z.production_admitted)))
   n+=1
  self.assertEqual(n,830)
 def test_tampered_policy_and_feature_rejection(self):
  r=next(r for r in self.d['broad'] if r['eligible'])
  f=dict(r['actions'][0]['features'])
  for bad in (b'{}',self.raw+b' ',bytearray(self.raw)):
   with self.assertRaises(ValueError):suggest((f,),bad)
  for bad in (dict(f,reach=True),dict(f,completion=float('nan')),dict(f,upper=4),dict(f,source='unknown'),dict(f,role='h'),dict(f,cheapest=99999),dict(f,guard=1-f['guard'])):
   with self.assertRaises(ValueError):suggest((bad,),self.raw)
  with self.assertRaises(ValueError):suggest((f,)*4,self.raw)
 def test_empty_advisory_abstention(self):
  z=suggest((),self.raw);self.assertEqual(z.status,'shadow_abstain');self.assertIsNone(z.suggested_index)
if __name__=='__main__':unittest.main()

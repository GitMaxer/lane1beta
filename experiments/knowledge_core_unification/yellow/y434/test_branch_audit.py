import json,unittest,os
from hashlib import sha256
from pathlib import Path
from copy import deepcopy
from .branch_audit import audit
class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  path=Path(os.environ.get('Y434_BRANCH_ARCHIVE',str(Path(__file__).with_name('branch_ab.json'))))
  if not path.is_file():raise unittest.SkipTest('Y434 exact raw capture external; set Y434_BRANCH_ARCHIVE')
  raw=path.read_bytes();assert sha256(raw).hexdigest()=='4cfba8fd02ce4cf190eb97cd862d961fba6ad73e4c76d7d97cc1604c4ecd1b7c'
  cls.data=json.loads(raw)
 def test_actual(self):
  x=audit(self.data);self.assertEqual(x['training_ticks'],40)
  self.assertEqual(sum(r['native_ticks'] for r in x['arms'].values()),84);self.assertEqual(sum(r['correct'] for r in x['arms'].values()),0)
  self.assertEqual(sum(r['immediate_eos'] for r in x['arms'].values()),12)
  self.assertLess(x['arms']['tree_temporal']['max_forensic_error'],2e-5);self.assertGreater(x['arms']['tree_sham']['max_forensic_error'],.5)
  for p in x['pairs']:
   self.assertTrue(p['cleanup_equal'] and p['h_distinct']);self.assertTrue(all(t['spike_equal'] and t['source_event_indices_equal'] for t in p['ticks']))
 def test_clock_and_mass(self):
  x=deepcopy(self.data);x['read']['B'][0]['rows'][2]['extra_motor_tick']=False
  with self.assertRaises(AssertionError):audit(x)
  x=deepcopy(self.data);x['read']['B'][1]['rows'][0]['branch_afferent_mass']=999
  with self.assertRaises(AssertionError):audit(x)
 def test_source_field(self):
  x=deepcopy(self.data);x['read']['B'][1]['h_sha']='0'*64
  with self.assertRaises(AssertionError):audit(x)
if __name__=='__main__':unittest.main()

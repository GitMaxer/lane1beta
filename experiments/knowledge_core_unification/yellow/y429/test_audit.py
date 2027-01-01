import unittest,json,os
from hashlib import sha256
from pathlib import Path
from copy import deepcopy
from .audit import audit

class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  path=Path(os.environ.get('Y429_RAW_ARCHIVE',str(Path(__file__).with_name('panel_ab.json'))))
  if not path.is_file():raise unittest.SkipTest('Y429 exact raw capture is external; set Y429_RAW_ARCHIVE')
  raw=path.read_bytes();assert sha256(raw).hexdigest()=='0e52ebadd5522778b20b8a7a47c0aa8f0bfbaeff692b4e23da55c3066993a5ed'
  cls.data=json.loads(raw)
 def test_actual(self):
  x=audit(self.data);self.assertEqual(x['training_ticks'],40)
  self.assertEqual(sum(r['total_ticks'] for s in x['stages'].values() for r in s['arms'].values()),154)
  self.assertEqual(sum(r['correct'] for r in x['stages']['A']['arms'].values()),7)
  self.assertEqual(sum(r['correct'] for r in x['stages']['B']['arms'].values()),0)
  self.assertEqual(sum(r['immediate_eos'] for r in x['stages']['B']['arms'].values()),14)
  for r in x['stages']['B']['source_separations']:
   self.assertTrue(r['h_distinct'] and r['cleanup_result_equal'])
   self.assertEqual(r['lanes']['mesh']['distinct'],0)
   self.assertEqual(r['lanes']['basal']['distinct'],0 if r['arm'] in ('stock','pre') else 2)
 def test_corruption(self):
  for key,val in (('mesh',{'sha':'0'*64}),('delivered_configured_ampa',99.0),('current_events',99)):
   x=deepcopy(self.data);r=x['read']['A'][0]['rows'][0]
   if key=='mesh':r[key].update(val)
   else:r[key]=val
   with self.assertRaises(AssertionError):audit(x)
 def test_mismatch(self):
  x=deepcopy(self.data);x['read']['A'][0]['generation']['registered_vocab_count']=100
  with self.assertRaises(AssertionError):audit(x)
  x=deepcopy(self.data);x['read']['A'][0]['rows'][0]['clocks'][1][0]+=1
  with self.assertRaises(AssertionError):audit(x)
if __name__=='__main__':unittest.main()

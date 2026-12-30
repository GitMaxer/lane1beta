import unittest
from audit_v12b_parity import fingerprint_diffs,timestamp_checks
class Tests(unittest.TestCase):
 def test_only_observed_wall_time(self):
  a=dict(stage='passive_parity_arm',mode='bare_stock',raw_owner='x',timestamps=[],normalized_owner='same',raw_rng='same')
  b=dict(a,mode='stock_observe',raw_owner='y',timestamps=[1])
  self.assertEqual(fingerprint_diffs(a,b),[])
  b['normalized_owner']='different'
  self.assertEqual(fingerprint_diffs(a,b),['normalized_owner'])
  b['raw_rng']='another'
  self.assertEqual(fingerprint_diffs(a,b),['normalized_owner','raw_rng'])
 def test_exact_timestamp_path(self):
  a=dict(path=['core','language_memory_records',0,'observed_at'],pair_id='x',value='2026-12-30T00:01:00+00:00')
  b=dict(a,value='2026-12-30T00:02:00+00:00')
  self.assertFalse(timestamp_checks([a],[b],['x'])[0]['equal'])
  with self.assertRaises(RuntimeError):timestamp_checks([a],[dict(b,path=['elsewhere','observed_at'])],['x'])
  with self.assertRaises(RuntimeError):timestamp_checks([a],[dict(b,value='2026-12-30T00:02:00+02:00')],['x'])
if __name__=='__main__':unittest.main()

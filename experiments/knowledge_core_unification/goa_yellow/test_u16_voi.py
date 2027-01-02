import gzip,json,unittest
from pathlib import Path
HERE=Path(__file__).parent
class VOI(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  with gzip.open(HERE/'U16_VOI_RESULTS.json.gz','rt') as f:cls.d=json.load(f)
 def test_unchanged_one_action_ceiling(self):
  rs=[r for p in self.d['parts'].values() for r in p['rows']]
  self.assertEqual(len(rs),9900)
  self.assertEqual(sum(bool(r['actions']) for r in rs),1340)
  self.assertTrue(all(len(r['actions'])<=1 for r in rs))
  ac=[a for r in rs for a in r['actions']]
  self.assertTrue(all(a['available'] and a['verified'] and a['same_endpoints'] and a['independent_support_gain']==1 for a in ac))
  self.assertEqual(sum(a['observed_gain'] for a in ac),1220)
 def test_hidden_and_pooled_ceiling(self):
  self.assertEqual(sum(p['hidden']['before_exact'] for p in self.d['parts'].values()),1100)
  self.assertEqual(sum(p['hidden']['after_exact'] for p in self.d['parts'].values()),1100)
  for p in self.d['parts'].values():
   for e in p['batches'].values():
    self.assertEqual(e['typed_reach'],e['oracle']);self.assertEqual(e['uncertainty'],e['oracle'])
    self.assertTrue(all(x['work']<=x['cap'] for x in e.values()))
if __name__=='__main__':unittest.main()

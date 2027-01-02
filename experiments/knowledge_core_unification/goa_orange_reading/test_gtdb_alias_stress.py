import unittest
from .benchmark_gtdb_alias_stress import alias_pairs,evaluate,load_alias_policy

class ActualAliasStressTests(unittest.TestCase):
 def test_same_chain_and_different_chain_authority(self):
  p=('d__A','p__P','c__C','o__X','f__X','g__G','s__S')
  q=('d__A','p__Q','c__X','o__Y','f__Y','g__G','s__T')
  rows=(p,q);counts,pairs=alias_pairs(rows,17,5);self.assertGreater(counts['same_chain'],0);self.assertGreater(counts['different_chain'],0)
  r=evaluate(rows,'a'*64,17,5);self.assertEqual(r['wrong_depth_authority_refusals'],r['directed_tests'])
  s=r['methods']['rank_slots']['stats']['same_chain/shorter_target/noise:0.0'];self.assertEqual(s['tie'],s['count'])
  for m in r['methods'].values():
   for z in m['stats'].values():self.assertEqual(z['count'],z['target_win']+z['tie']+z['wrong_depth_win'])
  self.assertIn('invalid',load_alias_policy()['stress'].lower())

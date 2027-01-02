import unittest
from experiment import panel
class TestContrast(unittest.TestCase):
 def test_equal_observed_and_safe(self):
  for target in ['cluster','random']:
   for local in [False,True]:
    r=panel(999,16,.0001,.2,.02,local,target,32,32)['result']
    self.assertEqual(r['full']['cert'],r['cascade']['cert'])
    self.assertGreaterEqual(r['full']['cert'],r['independent']['cert'])
    self.assertLessEqual(r['cascade']['pair_comparisons'],r['full']['pair_comparisons'])
    self.assertTrue(all(x['wrong']==x['bound_viol']==0 for x in r.values()))
 def test_pair_shared_error_gain(self):
  r=panel(11,16,.0001,.2,.02,True,'cluster',64,32)['result']
  self.assertGreater(r['cascade']['cert'],r['independent']['cert'])
  self.assertLess(r['cascade']['pair_comparisons'],r['full']['pair_comparisons'])
 def test_counters(self):
  r=panel(477,64,.001,1,.1,False,'random',7,16)
  self.assertEqual(r['reads'],33)
  self.assertEqual(r['result']['full']['pair_comparisons'],7*15)
if __name__=='__main__':unittest.main()

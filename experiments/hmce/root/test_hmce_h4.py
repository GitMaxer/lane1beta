import unittest,numpy as np
from hmce_h4 import *
class Tests(unittest.TestCase):
 def test_all_states_exact(self):
  s=np.tile(np.arange(4,dtype=np.uint8),32).reshape(2,64);self.assertEqual(pack(s).nbytes,32);self.assertTrue(np.array_equal(s,unpack(pack(s))))
 def test_equal_record_size_revision(self):
  r=evaluate(4903,128);self.assertEqual({v['record_bytes']for v in r['models'].values()},{256});c=r['models']['typed60'];self.assertTrue(c['same_identity_feature_bytes_after_revision']);self.assertEqual(c['category_full_exact'],128);self.assertTrue(c['unknown_conflict_distinct_exact'])
 def test_alias_refuses(self):
  r=evaluate(4903,128,True);self.assertTrue(all(v['identity']['unique_correct']==0 for v in r['models'].values()))
if __name__=='__main__':unittest.main()

import unittest
from audit_address import provenance_label
class TestProvenance(unittest.TestCase):
 def test_exact_unique_and_mismatch(self):
  cl=[dict(sha='pole1',index=7),dict(sha='pole1',index=7),dict(sha='pole2',index=5)]
  self.assertEqual(provenance_label(cl,'pole1',7),([7],'unique_match'))
  self.assertEqual(provenance_label(cl,'pole1',0),([7],'unique_mismatch'))
 def test_no_positive_and_ambiguous(self):
  cl=[dict(sha='pole1',index=-1),dict(sha='pole2',index=4),dict(sha='pole2',index=8)]
  self.assertEqual(provenance_label(cl,'pole1',0),([],'no_actual_positive_cleanup'))
  self.assertEqual(provenance_label(cl,'pole2',4),([4,8],'ambiguous'))
if __name__=='__main__':unittest.main(verbosity=2)

import copy,json,unittest
from pathlib import Path
from verify_balanced_guarded_b import verify_candidate
from verify_phase_acquisition import verify_feature

class CandidateReceiptTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
    p=Path(__file__).parent/'ORANGE12_BALANCED_GUARDED_7611.json'
    cls.r=json.loads(p.read_text())['arms']['phase_balanced']['B_fork']
 def run_check(self,r):return verify_candidate(r,verify_feature)
 def test_actual_negative(self):
    v=self.run_check(self.r)
    self.assertEqual(v['outcome'],dict(A_previous_correct=6,A_retained=0,B_correct=0))
    self.assertEqual(v['positive'],v['positive_retained']);self.assertEqual(v['shared_dense_shadows'],8)
 def test_foreign_owner(self):
    r=copy.deepcopy(self.r);r['B_arms']['balanced_guarded']['lessons'][0]['old_witnesses'][0]['owner']='foreign'
    with self.assertRaisesRegex(ValueError,'old source witness'):self.run_check(r)
 def test_wrong_label(self):
    r=copy.deepcopy(self.r);r['B_arms']['balanced_guarded']['lessons'][0]['credit'][0]['local']['certificate']['old_label_cols'][0]=11
    with self.assertRaisesRegex(ValueError,'old guard actual receipt order'):self.run_check(r)
 def test_old_margin_violation(self):
    r=copy.deepcopy(self.r);q=r['B_arms']['balanced_guarded']['lessons'][0]['credit'][0]['local']['certificate'];q['old_post_gaps'][0]=-1.
    with self.assertRaisesRegex(ValueError,'old positive actual margin lost'):self.run_check(r)
 def test_wrong_summary(self):
    r=copy.deepcopy(self.r);r['B_arms']['balanced_guarded']['outcome']['B_correct']=6
    with self.assertRaisesRegex(ValueError,'B strict outcome discrepancy'):self.run_check(r)
 def test_missing_reference(self):
    r=copy.deepcopy(self.r);r['reference_exact']=False
    with self.assertRaisesRegex(ValueError,'reference exact'):self.run_check(r)
if __name__=='__main__':unittest.main()

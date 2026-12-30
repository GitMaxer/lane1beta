import copy,json,unittest
from pathlib import Path
from verify_adaptive_behavior_transaction import verify_backoff
from verify_phase_acquisition import verify_feature
class BackoffReceiptTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
    p=Path(__file__).parent
    q=json.loads((p/'ORANGE14_BACKOFF_7611.json').read_text())
    cls.r=q['arms']['phase_balanced']['B_fork']
    cls.prior=json.loads((p/'ORANGE13_TRANSACTION_7611.json').read_text())['arms']['phase_balanced']['B_fork']
 def data(self):return copy.deepcopy(self.r)
 def check(self,r):return verify_backoff(r,verify_feature,self.prior)
 def attempts(self,r):return r['B_arms']['backoff_waterfill']['lessons']
 def test_actual(self):
    v=self.check(self.r);self.assertEqual(v['outcome'],dict(A_previous_correct=6,A_retained=6,B_correct=3,accepted=2,attempted=8));self.assertEqual(v['attempted_train_ticks'],64);self.assertEqual(v['committed_train_ticks'],16);self.assertEqual(v['rejected_train_ticks'],48);self.assertEqual(v['exact_prior_full_dose'],4)
 def test_unauthorized_dose(self):
    r=self.data();self.attempts(r)[2]['dose']=.125
    with self.assertRaisesRegex(ValueError,'dose and teacher schedule'):self.check(r)
 def test_retry_reused_wrong_owner(self):
    r=self.data();self.attempts(r)[2]['captured_old_witnesses'][0]['owner_sha']='a'*64
    with self.assertRaisesRegex(ValueError,'reused witness'):self.check(r)
 def test_retry_wrong_onset(self):
    r=self.data();self.attempts(r)[2]['mesh'][0]['input_sha']='a'*64
    with self.assertRaisesRegex(ValueError,'pre-write onset mismatch'):self.check(r)
 def test_scaled_norm_forged(self):
    r=self.data();self.attempts(r)[2]['credit'][0]['local']['certificate']['pre_dose_norm']*=.5
    with self.assertRaisesRegex(ValueError,'scaled coefficient'):self.check(r)
 def test_rejected_state_changed(self):
    r=self.data();self.attempts(r)[2]['transaction']['after']['owner_sha']='a'*64
    with self.assertRaisesRegex(ValueError,'rollback mismatch'):self.check(r)
 def test_forged_prior(self):
    r=self.data();self.attempts(r)[0]['transaction']['prior_full_dose_exact']=False
    with self.assertRaisesRegex(ValueError,'prior full-dose parity'):self.check(r)
 def test_missing_retry(self):
    r=self.data();self.attempts(r).pop(3)
    with self.assertRaisesRegex(ValueError,'dose and teacher schedule'):self.check(r)
if __name__=='__main__':unittest.main()

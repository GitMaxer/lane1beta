import copy,json,unittest
from pathlib import Path
from verify_behavior_transaction import verify_transaction
from verify_phase_acquisition import verify_feature

class TransactionReceiptTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
    p=Path(__file__).parent
    q=json.loads((p/'ORANGE13_TRANSACTION_7611.json').read_text())
    cls.r=q['arms']['phase_balanced']['B_fork']
    cls.ref=json.loads((p/'PHASE_BALANCED_7611_COMPLETE.json').read_text())['arms']['phase_balanced']['B_fork']
 def data(self):return copy.deepcopy(self.r)
 def check(self,r):return verify_transaction(r,verify_feature,self.ref)
 def tx(self,r,i):return r['B_arms']['transaction_waterfill']['lessons'][i]['transaction']
 def test_actual(self):
    v=self.check(self.r);self.assertEqual(v['outcome'],dict(A_previous_correct=6,A_retained=6,B_correct=3,accepted=2,attempted=4));self.assertEqual(v['committed_train_ticks'],16);self.assertEqual(v['rejected_train_ticks'],16);self.assertEqual(v['exact_control_prefix'],2)
 def test_accept_forgotten(self):
    r=self.data();self.tx(r,1)['accepted']=True
    with self.assertRaisesRegex(ValueError,'admission'):self.check(r)
 def test_rollback_corrupt(self):
    r=self.data();self.tx(r,1)['after']['owner_sha']='a'*64
    with self.assertRaisesRegex(ValueError,'rollback mismatch'):self.check(r)
 def test_gate_foreign_owner(self):
    r=self.data();self.tx(r,0)['gate_owner']='a'*64
    with self.assertRaisesRegex(ValueError,'gate owner'):self.check(r)
 def test_held_in_gate(self):
    r=self.data();self.tx(r,0)['gate'][r['AH'][0]]=r['evaluations']['2'][r['AH'][0]]
    with self.assertRaisesRegex(ValueError,'inventory'):self.check(r)
 def test_wrong_ticks(self):
    r=self.data();self.tx(r,1)['candidate']['tick']+=1
    with self.assertRaisesRegex(ValueError,'clock'):self.check(r)
 def test_false_prefix(self):
    r=self.data();self.tx(r,2)['control_prefix_exact']=True
    with self.assertRaisesRegex(ValueError,'prefix'):self.check(r)
 def test_false_final(self):
    r=self.data();r['B_arms']['transaction_waterfill']['outcome']['B_correct']=6
    with self.assertRaisesRegex(ValueError,'outcome'):self.check(r)
if __name__=='__main__':unittest.main()

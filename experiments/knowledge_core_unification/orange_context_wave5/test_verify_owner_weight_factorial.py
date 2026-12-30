import copy,json,unittest
from pathlib import Path
from verify_owner_weight_factorial import verify_factorial
from verify_phase_acquisition import verify_feature
class FactorialReceiptTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
    p=Path(__file__).parent
    q=json.loads((p/'ORANGE15_FACTORIAL_7611.json').read_text());cls.r=q['arms']['phase_balanced']['B_fork']
    cls.prior=json.loads((p/'ORANGE13_TRANSACTION_7611.json').read_text())['arms']['phase_balanced']['B_fork']
 def data(self):return copy.deepcopy(self.r)
 def a(self,r):return r['B_arms']['causal_factorial']
 def check(self,r):return verify_factorial(r,verify_feature,self.prior)
 def test_actual(self):
    v=self.check(self.r);self.assertEqual(v['outcome'],dict(C0W0=4,C1W1=0,C0W1=0,C1W0=2,zero=2));self.assertTrue(v['zero_readout_bit_exact'])
 def test_wrong_hybrid(self):
    r=self.data();self.a(r)['cells']['C0W1']['hybrid']['other_sha']='a'*64
    with self.assertRaisesRegex(ValueError,'hybrid digest'):self.check(r)
 def test_wrong_base_restore(self):
    r=self.data();self.a(r)['cells']['C1W0']['base_restored']['owner_sha']='a'*64
    with self.assertRaisesRegex(ValueError,'base restoration'):self.check(r)
 def test_wrong_zero_weight(self):
    r=self.data();self.a(r)['zero']['w_sha']='a'*64
    with self.assertRaisesRegex(ValueError,'zero factor'):self.check(r)
 def test_zero_local_write(self):
    r=self.data();self.a(r)['zero']['lesson']['credit'][0]['local']['applied_norm']=.01
    with self.assertRaisesRegex(ValueError,'zero local dose'):self.check(r)
 def test_gate_summary(self):
    r=self.data();self.a(r)['cells']['C1W0']['correct']=4
    with self.assertRaisesRegex(ValueError,'read counters'):self.check(r)
 def test_wrong_held(self):
    r=self.data();a=self.a(r);a['cells']['C0W0']['rows'][r['AH'][0]]=r['evaluations']['2'][r['AH'][0]]
    with self.assertRaisesRegex(ValueError,'inventory'):self.check(r)
if __name__=='__main__':unittest.main()

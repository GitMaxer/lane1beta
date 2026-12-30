"""Actual archived receipt fixtures for behavior admission; no native rollout."""
import copy,json,unittest
from pathlib import Path
from behavior_transaction import strict_gate
class GateTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
    p=Path(__file__).parent
    q=json.loads((p/'PHASE_BALANCED_7611_COMPLETE.json').read_text())
    r=q['arms']['phase_balanced']['B_fork'];cls.A=r['A'];cls.expected=r['evaluations']['2']
    cls.good={s:cls.expected[s]for s in cls.A}
    final=r['B_arms']['waterfill']['evaluations']['1'];cls.bad={s:final[s]for s in cls.A}
 def test_full_correct(self):
    accepted,counts=strict_gate(self.good,self.A,self.expected);self.assertTrue(accepted);self.assertTrue(all(counts.values()))
 def test_wrong_content(self):
    accepted,counts=strict_gate(self.bad,self.A,self.expected);self.assertFalse(accepted);self.assertFalse(any(counts.values()))
 def test_missing_train(self):
    x=dict(self.good);x.pop(self.A[0])
    with self.assertRaises(ValueError):strict_gate(x,self.A,self.expected)
 def test_held_not_gate(self):
    x=dict(self.good);extra=next(s for s in self.expected if s not in self.A);x[extra]=self.expected[extra]
    with self.assertRaises(ValueError):strict_gate(x,self.A,self.expected)
 def test_forged_correct(self):
    x=copy.deepcopy(self.bad);x[self.A[0]]['correct']=True
    with self.assertRaises(ValueError):strict_gate(x,self.A,self.expected)
 def test_wrong_expectation(self):
    x=copy.deepcopy(self.expected);x[self.A[0]]['expected']='foreign'
    with self.assertRaises(Exception):strict_gate(self.good,self.A,x)
if __name__=='__main__':unittest.main()

import unittest,numpy as np
from .wave21_dose import allocate,schedule_for
class DoseTests(unittest.TestCase):
 def test_floor_cap_and_budget(self):
  q=allocate(dict(a=500.,b=0.,c=1.,d=1.,e=0.));self.assertEqual(sum(q.values()),50);self.assertEqual(q['a'],14);self.assertTrue(all(6<=x<=14 for x in q.values()))
 def test_equal_and_source_balance(self):
  q=allocate(dict(a=1.,b=1.,c=1.,d=1.,e=1.));self.assertEqual(set(q.values()),{10});r=[dict(answer=w,key=(w,k))for w in q for k in range(3)];s=schedule_for(r,q,np.random.default_rng(42));self.assertEqual(len(s),50)
  from collections import Counter
  c=Counter(x['key']for x in s);self.assertTrue(all(3<=v<=4 for v in c.values()));self.assertEqual(len(c),15)
if __name__=='__main__':unittest.main()

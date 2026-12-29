import unittest
import torch
from probe import sha
from online_eligibility import Bank
class BankTests(unittest.TestCase):
 def event(self,w,tick,x,used=True,i=0,pos=0,target=1):return dict(key=(w,i,pos),target=target,tick=tick,used=used,status='scored' if used else 'eventless',fresh=used,read_sha=sha(x))
 def test_two_generations(self):
  b=Bank();x=torch.arange(4,dtype=torch.float32)
  for n in range(1,5):b.record(self.event(n,n,x),x)
  self.assertEqual([x['wave'] for x in b.view()],[3,4]);self.assertEqual(len(b.rows()),2)
 def test_eventless_no_insert(self):
  b=Bank();x=torch.zeros(3);b.record(self.event(1,1,x,False),x);self.assertEqual(b.view(),[])
 def test_reject_stale_or_wrong_read(self):
  b=Bank();x=torch.zeros(3);b.record(self.event(1,1,x),x)
  with self.assertRaises(AssertionError):b.record(self.event(1,1,x),x)
  with self.assertRaises(AssertionError):b.record(self.event(2,2,x),x+1)
 def test_stored_clone(self):
  b=Bank();x=torch.ones(3);z=self.event(1,1,x);b.record(z,x);x.fill_(2);self.assertEqual(sha(b.rows()[0][1]),z['read_sha'])
if __name__=='__main__':unittest.main()

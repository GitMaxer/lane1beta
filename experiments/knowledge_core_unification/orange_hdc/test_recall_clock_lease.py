import unittest
from recall_clock_lease import issue,current,legacy
from ziwago.memory.dual_hippocampus import ThetaClock
class ClockLease(unittest.TestCase):
    def test_domain_and_scope(self):
        o=object();s=object();h='a'*64
        for dwell in(1,2,3,4,8):
            c=ThetaClock(mode='token',cycle_steps=8);c.step(token_event=True)
            z=issue(o,s,h,c,0,(1,2),(.4,.2),64)
            for i in range(1,80):
                c.step(token_event=i%dwell==0)
                self.assertEqual(current(z,o,s,h,c,i),i<64 and i//dwell<8)
                self.assertEqual(legacy(z,c,i),i<8)
            self.assertFalse(current(z,object(),s,h,c,0));self.assertFalse(current(z,o,object(),h,c,0));self.assertFalse(current(z,o,s,'b'*64,c,0))
        c=ThetaClock(mode='token',cycle_steps=8);z=issue(o,s,h,c,10,(1,),(.4,),16)
        for i in range(30):c.step(token_event=False)
        self.assertFalse(current(z,o,s,h,c,26));self.assertFalse(current(z,o,s,h,c,9));self.assertFalse(current(z,o,s,h,ThetaClock(mode="token",cycle_steps=8),11))
        c.configure('fast',8);self.assertFalse(current(z,o,s,h,c,11))
        for mode in ('baseline','fast'):
            c=ThetaClock(mode=mode,cycle_steps=8);z=issue(o,s,h,c,0,(1,),(.4,),512)
            for i in range(1,200):
                c.step(token_event=False)
                self.assertEqual(current(z,o,s,h,c,i),legacy(z,c,i))

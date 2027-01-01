import unittest,numpy as np
from .latch import fit,decide
from ..y381.receipt import pack
class Test(unittest.TestCase):
 def row(self,i,current):
    raw=np.zeros(128,dtype=np.float32);spikes=np.zeros((2,128),dtype=np.float32);src=np.full(128,-1,dtype=np.int32)
    if current:raw[i]=1;spikes[0,i]=1;src[i]=0
    return dict(raw=pack(raw),sources=pack(src,'<i4'),current_events=int(current),lanes={'spikes':pack(spikes)})
 def test_no_inert_duplicate(self):
    a=[self.row(0,i in (1,5)) for i in range(8)];b=[self.row(1,i in (1,5)) for i in range(8)]
    r=decide(a,fit({'a':a,'b':b}));self.assertEqual((r['winner'],r['tick'],r['previous_active_tick']),('a',6,2))
    q=[self.row(0,i==1) for i in range(8)];self.assertIsNone(decide(q,fit({'a':a,'b':b}))['winner'])
 def test_no_tie_or_single_lane(self):
    a=[self.row(0,True) for _ in range(8)];self.assertIsNone(decide(a,fit({'a':a,'b':a}))['winner'])
if __name__=='__main__':unittest.main()

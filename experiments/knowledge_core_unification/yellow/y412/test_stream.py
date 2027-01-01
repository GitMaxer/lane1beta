import unittest,numpy as np
from .stream import Compiled,decision_signature
from ..y410.latch import decide
from ..y381.receipt import pack
class Test(unittest.TestCase):
 def row(self,rng,active):
    z=rng.integers(0,2,128,dtype=np.int32);raw=z.astype(np.float32)*rng.normal(size=128).astype(np.float32) if active else np.zeros(128,dtype=np.float32);spikes=rng.integers(0,2,(2,128)).astype(np.float32) if active else np.zeros((2,128),dtype=np.float32);src=np.where(raw!=0,0,-1).astype(np.int32)
    return dict(raw=pack(raw),sources=pack(src,'<i4'),current_events=int((src>=0).sum()),lanes={'spikes':pack(spikes)})
 def test_random_and_collinear(self):
    rng=np.random.default_rng(20261231)
    for _ in range(12):
        p={str(i):[self.row(rng,t%3!=0) for t in range(8)] for i in range(4)};c=Compiled(p)
        for rows in list(p.values())+[[self.row(rng,t%2==0) for t in range(8)]]:
            s=c.new()
            for t,row in enumerate(rows):self.assertEqual(decision_signature(s.push(row)),decision_signature(decide(rows[:t+1],c.plan)))
    p={'a':p['0'],'b':p['0']};c=Compiled(p);s=c.new()
    for t,row in enumerate(p['a']):self.assertEqual(decision_signature(s.push(row)),decision_signature(decide(p['a'][:t+1],c.plan)))
 def test_near_margin_falls_back(self):
    def row(extra,idx):
        raw=np.zeros(128,dtype=np.float32);raw[0]=1;raw[1]=extra;src=np.where(raw!=0,0,-1).astype(np.int32);sp=np.zeros((2,128),dtype=np.float32);sp[0,idx]=1
        return dict(raw=pack(raw),sources=pack(src,'<i4'),current_events=int((src>=0).sum()),lanes={'spikes':pack(sp)})
    p={'a':[row(0,0)]*8,'b':[row(1e-4,1)]*8};c=Compiled(p);stream=c.new()
    for t,z in enumerate(p['a']):self.assertEqual(decision_signature(stream.push(z)),decision_signature(decide(p['a'][:t+1],c.plan)))
    self.assertGreater(stream.fallbacks,0)
if __name__=='__main__':unittest.main()

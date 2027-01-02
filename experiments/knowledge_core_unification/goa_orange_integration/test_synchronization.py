import unittest
import numpy as np
from .region import SourcePin
from .transport import Transport,discrepancy
from .synchronization import synchronize,average_direct_and_via

class TestSync(unittest.TestCase):
    def setUp(self):
        self.v={'AB':'1','BC':'1','AC':'1'};r=np.array([[0.,-1.],[1.,0.]])
        self.ab=Transport('s','c','A','B',r,[1,2],(SourcePin('AB','1'),));self.bc=Transport('s','c','B','C',r,[2,3],(SourcePin('BC','1'),));via=self.ab.then(self.bc)
        self.ac=Transport('s','c','A','C',via.rotation,via.shift,(SourcePin('AC','1'),))

    def test_exact_gauge_and_pin_union(self):
        m=synchronize(self.ab,self.bc,self.ac,versions=self.v)
        for a,b in zip((m.ab,m.bc,m.ac),(self.ab,self.bc,self.ac)):
            self.assertLess(max(discrepancy(a,b,versions=self.v)),1e-12);self.assertEqual(len(a.pins),3)
        self.assertFalse(m.execution_permitted)

    def test_noisy_cycle_closure_and_baseline(self):
        noisy=Transport('s','c','A','C',self.ac.rotation,self.ac.shift+[1,0],self.ac.pins)
        m=synchronize(self.ab,self.bc,noisy,versions=self.v)
        self.assertLess(max(discrepancy(m.ab.then(m.bc),m.ac,versions=self.v)),1e-12)
        av=average_direct_and_via(noisy,self.ab.then(self.bc),versions=self.v)
        np.testing.assert_allclose(av.shift,(noisy.shift+self.ac.shift)/2)

    def test_parity_and_stale_refusal(self):
        reflection=np.diag([1.,-1.]);bad=Transport('s','c','A','C',reflection@self.ac.rotation,self.ac.shift,self.ac.pins)
        with self.assertRaises(ValueError):synchronize(self.ab,self.bc,bad,versions=self.v)
        with self.assertRaises(ValueError):synchronize(self.ab,self.bc,self.ac,versions={'AB':'1','BC':'1','AC':'2'})

if __name__=='__main__':unittest.main()

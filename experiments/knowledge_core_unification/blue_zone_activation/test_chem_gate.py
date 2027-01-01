import unittest
import numpy as np
from .geometry import Geometry,Reader
from .chem_gate import ChemReader
class ChemContract(unittest.TestCase):
    def test_reference_parity_and_state_effect(self):
        rng=np.random.default_rng(1337);g=Geometry(2027)
        for mode in ('embedded','external','factorized'):
            frames=[g.frame(rng.normal(size=(3,64)),mode)for _ in range(32)]
            y=np.arange(32)%3
            a=Reader.fit(g,mode,512,frames[:18],y[:18],frames[18:26],y[18:26])
            b=ChemReader(g,mode,512,a.weights,a.gate)
            diff=0
            for f in frames[26:]:
                p=f.digest
                for z,w in zip(a.read(f,3,1.,0.),b.read(f,3,1.,0.)):
                    np.testing.assert_array_equal(z,w)
                a1,j,g1=b.read(f,3,1.,0.);a2,k,g2=b.read(f,3,.78,.2)
                diff+=int(np.max(abs(a1-a2))>1e-8)
                self.assertEqual(p,f.digest)
            self.assertEqual(diff,6)
if __name__=='__main__':unittest.main()

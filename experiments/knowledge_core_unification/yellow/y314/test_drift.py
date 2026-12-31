import unittest
import numpy as np
from .geometry import anchors
class DriftTest(unittest.TestCase):
    def test_disjoint_anchor_only(self):
        names=['a','b','c','d'];v=np.arange(128,dtype=float)*.01
        rows={(s,0):np.stack([np.ones(128)*i,np.ones(128)*i+v]) for i,s in enumerate(names)}
        rows['held',1]=np.stack([np.ones(128),np.ones(128)*999.])
        np.testing.assert_allclose(anchors(rows,names),v,rtol=0.,atol=1e-14)
        rows['held',1][1]*=17
        np.testing.assert_allclose(anchors(rows,names),v,rtol=0.,atol=1e-14)
if __name__=='__main__':unittest.main()

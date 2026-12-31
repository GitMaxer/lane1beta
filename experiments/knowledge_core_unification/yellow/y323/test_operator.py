import unittest
import numpy as np
from .operator import unit_feature,old_span,proposal,read
class Tests(unittest.TestCase):
    def test_exact_old_protection_equal_norm(self):
        a=np.eye(128)[0];b=unit_feature(np.eye(128)[0]+np.eye(128)[1]);y=np.arange(4,dtype=float);z=np.ones(4)
        w=np.zeros((128,4));w,_=proposal(w,a,y);Q=old_span([a])
        p,receipt=proposal(w,b,z,Q);q,control=proposal(w,b,z)
        np.testing.assert_array_equal(read(p,a),read(w,a));self.assertGreater(np.linalg.norm(read(q,a)-read(w,a)),0.)
        self.assertAlmostEqual(receipt['delta_norm'],control['delta_norm'])
        r,rec=proposal(p,a,z,Q);self.assertFalse(rec['applied']);np.testing.assert_array_equal(r,p)
    def test_missing_and_invalid(self):
        self.assertIsNone(unit_feature(np.zeros(128)))
        with self.assertRaises(ValueError):unit_feature(np.full(128,np.nan))
if __name__=='__main__':unittest.main()

"""Pure strict comparator and independently pinned archive entry controls."""
import unittest
import numpy as np
from .diagnose import lanes,evaluate
from ..y381.receipt import pack
from ..y382.test_receipts import row

class Test(unittest.TestCase):
    def test_strict_comparator_tie_and_refractory(self):
        a=row(1)['rows'][0];v=np.ones((2,128),dtype='<f4');v[0,1]=2.;v[0,2]=2.
        refr=np.zeros_like(v);refr[0,2]=1
        a['lanes']['voltage']=pack(v);a['lanes']['threshold']=pack(np.ones_like(v));a['lanes']['refractory']=pack(refr)
        z=lanes(a);self.assertFalse(z['ideal'][0,0]);self.assertTrue(z['ideal'][0,1]);self.assertFalse(z['ideal'][0,2]);self.assertEqual(int(z['ideal'].sum()),1)
    def test_invalid_archive_before_parse(self):
        with self.assertRaisesRegex(ValueError,'raw pin'):evaluate(b'not JSON','0'*64)

if __name__=='__main__':unittest.main()

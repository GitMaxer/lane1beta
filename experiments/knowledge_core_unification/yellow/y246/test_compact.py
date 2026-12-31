from dataclasses import replace
import unittest
import numpy as np
from ..y245.test_influence import setup,projected_reference
from ..y245.influence import DeletionPlan
from .compact import Compact

class CompactTests(unittest.TestCase):
    def test_matched_and_blocks(self):
        for seed in (21141,21143):
            for width in (256,512):
                m,q=setup(seed,width,32);p=DeletionPlan.compile(m,'c',('A','B'));c=Compact.compile(m,'c',('A','B'))
                self.assertEqual(p.sources,c.sources);self.assertEqual(p.valid,c.valid)
                self.assertEqual(p.variants.nbytes,(c.left.nbytes+c.right.nbytes)*4)
                for path in (('A',),('A','B','A','A','B'),('A','B')*32):
                    expected=projected_reference(m,q,path,p)
                    for chunk in (1,17,128):
                        np.testing.assert_allclose(c.sensitivity(q,path,chunk=chunk),expected,atol=2e-13,rtol=1e-8)
    def test_refusal_and_stale(self):
        m,q=setup(21147,256,16);p=Compact.compile(m,'c',('A','B'))
        self.assertTrue(np.isnan(p.sensitivity(q,('A','B'))).all())
        self.assertIsNone(replace(p,left=p.left*0).sensitivity(q,('A',)))
        with self.assertRaises(ValueError):p.sensitivity(q,('A',),chunk=True)
        self.assertTrue(m.revoke(p.sources[0][1]));self.assertIsNone(p.sensitivity(q,('A',)))
if __name__=='__main__':unittest.main()

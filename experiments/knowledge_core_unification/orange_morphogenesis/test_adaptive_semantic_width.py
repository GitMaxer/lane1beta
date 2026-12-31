import unittest
from .adaptive_semantic_width import stability,fit_thresholds,select_width
import numpy as np
class TestSemanticWidth(unittest.TestCase):
    def test_confidence_and_expand(self):
        q=np.array([1.,0.,1.,0.]);C=np.array([[1.,0.,1.,0.],[0.,1.,0.,1.]])
        s=stability(q,C);self.assertTrue(s['stable']);self.assertEqual(s['winner'],0)
        widths=(4,8);cal=[dict(reference=0,scores={4:s,8:s})for _ in range(5)];t=fit_thresholds(cal,widths);self.assertEqual(select_width({4:s,8:s},widths,t),(4,0));bad=dict(winner=1,stable=False,gap=0);self.assertEqual(select_width({4:bad,8:s},widths,t),(8,0))

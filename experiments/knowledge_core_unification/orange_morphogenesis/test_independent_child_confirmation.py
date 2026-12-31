import unittest,numpy as np
from .independent_child_confirmation import confirm
class TestConfirmation(unittest.TestCase):
    def test_frozen_child_rejected_on_reversal(self):
        x=np.tile(np.eye(2),(4,1));p=x.mean(0);ch=dict(k=2,centers=np.eye(2),fields=np.eye(2))
        good,diag=confirm(p,ch,x,x);self.assertIs(good,ch)
        bad,diag=confirm(p,ch,x,x[:,::-1]);self.assertIsNone(bad)
        self.assertFalse(diag['admitted'])

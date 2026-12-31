import unittest,numpy as np
from .observable_feature_probe import fit_observable
class ObservableProbeTests(unittest.TestCase):
    def test_micro_residue_does_not_make_semantic_evidence(self):
        y=np.tile([-1,1],8);X=np.ones((len(y),16));X[:,0]+=y*8e-8
        q=fit_observable(X,y)
        z,score,valid=q.predict(X)
        self.assertEqual(q.basis.shape[1],0);self.assertFalse(valid.any());self.assertTrue(np.all(z==0))
    def test_clear_physical_contrast_and_zero_residual(self):
        y=np.tile([-1,1],8);X=np.zeros((len(y),16));X[:,0]=y*.2;X[:,1]=1.
        q=fit_observable(X,y);z,score,valid=q.predict(X)
        self.assertEqual(q.basis.shape[1],1);np.testing.assert_array_equal(z,y);self.assertTrue(valid.all())
        result,score,valid=q.predict(X.mean(0)[None]);self.assertFalse(valid[0]);self.assertEqual(result[0],0)
    def test_fit_only_fixed_geometry(self):
        Y=np.ones((16,8));y=np.tile([-1,1],8);Y[:,0]+=y*.1
        q=fit_observable(Y,y);held=np.zeros((1,8));held[0,4]=100
        # A novel direction outside the FIT observable basis is not evidence.
        held[0,0]=1.
        self.assertFalse(q.predict(held)[2][0])

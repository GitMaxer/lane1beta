import unittest,numpy as np
from .reversal_physical_embedding import pair,reverse,fit_parity,paired_kmeans
from .paired_physical_embedding import nearest
class TestReversal(unittest.TestCase):
    def test_reflection(self):
        r=np.random.default_rng(136);a=r.normal(size=(40,5));b=r.normal(size=(40,5));x=pair(a,b);y=x+r.normal(size=x.shape)*.01;g=np.repeat(np.arange(10),4)
        np.testing.assert_array_equal(pair(b,a),reverse(x))
        model=fit_parity(x,y,g,136);z=model.transform(x,8);zz=model.transform(reverse(x),8);np.testing.assert_allclose(zz,reverse(z),atol=1e-12)
        c=paired_kmeans(z,6,136);np.testing.assert_array_equal(c[3:],reverse(c[:3]));l=nearest(z,c);lr=nearest(reverse(z),c);np.testing.assert_array_equal(lr,(l+3)%6)

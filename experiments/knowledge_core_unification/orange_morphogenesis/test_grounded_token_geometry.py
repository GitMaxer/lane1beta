import unittest,numpy as np
from .grounded_token_geometry import features,vocabulary,matrix,fit,embed
class TestTokenGeometry(unittest.TestCase):
    def test_composition_and_64D(self):
        names={1:'Ġstanding',2:'Ġsitting',3:'Ġstand',4:'Ġsit'}
        rows=[features([1,2],names,'composed')]*4+[features([2,1],names,'composed')]*4
        v=vocabulary(rows);x=matrix(rows,v);y=np.tile(np.eye(2),(4,1));mu,c=fit(x,y,.1)
        self.assertEqual(embed(x,mu,c).shape,(8,64));self.assertFalse(np.array_equal(x[0],x[-1]))
        self.assertIn(('char','sta'),v)

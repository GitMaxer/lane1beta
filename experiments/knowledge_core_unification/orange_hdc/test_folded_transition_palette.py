import unittest,torch,numpy as np
from folded_transition_palette import Palette
class FoldPalette(unittest.TestCase):
 def test_exact_value_palette_and_wrong_integer_geometry(self):
    c=np.zeros((4,256),dtype=np.uint8);c[0,1]=1;c[0,3]=2;c[1,2]=1;c[1,4]=2;c[2,11]=1;c[3,12]=1;c[3,13]=3
    v=torch.from_numpy(c.T.copy()).float();v=v/v.norm(dim=0,keepdim=True);p=Palette.build(c,v.contiguous());self.assertTrue(torch.equal(p.decode(0,4).view(torch.int32),v.view(torch.int32)));self.assertTrue(torch.equal(p.decode(1,3),v[:,1:3]));self.assertLess(len(p.palette),4)
    bad=v.clone();bad[0,0]=.1
    with self.assertRaises((ValueError,RuntimeError)):Palette.build(c,bad.contiguous())
    bad=v.clone();bad[0,0]=-0.
    with self.assertRaises((ValueError,RuntimeError)):Palette.build(c,bad.contiguous())

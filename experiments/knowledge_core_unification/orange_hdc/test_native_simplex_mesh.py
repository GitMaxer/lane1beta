import unittest,math
import torch,numpy as np
from proposal import ANGLE,mix_native
from simplex_transport import Atlas
from native_simplex_mesh import apply_geometry
class Mesh(unittest.TestCase):
 def test_stock_exact_source_and_sham(self):
  rng=np.random.default_rng(42);x=torch.from_numpy(rng.normal(size=64).astype(np.float32));r=torch.from_numpy(rng.normal(size=64).astype(np.float32));stock,changed=mix_native(x,r,'context');self.assertTrue(changed);a=Atlas(5,64,('a','b'),ANGLE);z,c,why=apply_geometry(x,stock,changed,a,'a','stock');self.assertIs(z,stock);self.assertEqual(why,'stock');q1,_,_=apply_geometry(x,stock,changed,a,'a','simplex');q2,_,_=apply_geometry(x,stock,changed,a,'b','simplex');cos=float(torch.dot(torch.nn.functional.normalize(q1,dim=0),torch.nn.functional.normalize(q2,dim=0)));self.assertAlmostEqual(cos,math.cos(2*ANGLE),places=6);s1,_,_=apply_geometry(x,stock,changed,a,'a','common');s2,_,_=apply_geometry(x,stock,changed,a,'b','common');self.assertTrue(torch.equal(s1,s2));z,c,why=apply_geometry(x,x,False,a,'a','simplex');self.assertIs(z,x);self.assertFalse(c)
 def test_antipode_same_support(self):
  a=Atlas(5,64,('a','b'),ANGLE);x=torch.from_numpy((-a.anchor).astype(np.float32));stock=x.clone();
  for mode in('simplex','common'):
   z,c,w=apply_geometry(x,stock,True,a,'a',mode);self.assertIs(z,stock);self.assertEqual(w,'simplex_support_refusal')

import unittest
import numpy as np
import local_history as r3

class LocalHistory(unittest.TestCase):
 def test_literal_route_and_no_gold(self):
  raw='Наблюдаем: ent000 role2 ctx1'.encode();span=lambda literal:{'start':raw.index(literal.encode()),'end':raw.index(literal.encode())+len(literal.encode())}
  source={'raw':raw.decode(),'identity':span('ent000'),'role':span('role2'),'context':[span('ctx1')],'teacher_target':999}
  self.assertEqual(r3.route_key(source),('ent000',2,1));source['teacher_target']=0;self.assertEqual(r3.route_key(source),('ent000',2,1))
 def test_prior_only_exact_match(self):
  h={('e',0,1):(2,10),('e',3,1):(3,11),('e',2,0):(4,12),('other',0,1):(9,99)}
  self.assertEqual(r3.history_reference(h,('e',2,1)),((2,10),2,(4,12)));del h['e',0,1];self.assertEqual(r3.history_reference(h,('e',2,1)),((3,11),1,(4,12)));self.assertEqual(r3.history_reference({},('e',2,1)),(None,0,None))
 def test_local_attenuates_shared_block_only(self):
  x=np.array([1.,0.,1.,0.]);z=np.array([1.,0.,0.,1.]);y,m=r3.local_direction(x,z,[slice(0,2),slice(2,4)]);self.assertEqual(m,1);self.assertTrue(np.array_equal(y,[.5,0.,1.,0.]));self.assertLess(np.linalg.norm(y),np.linalg.norm(x));y,m=r3.local_direction(x,None,[slice(0,2),slice(2,4)]);self.assertTrue(np.array_equal(x,y));self.assertEqual(m,0)
 def test_exact_angle_and_norm(self):
  g=np.random.default_rng(42);x=g.normal(size=64);x/=np.linalg.norm(x);y=x.copy();y[:20]*=.5;z=r3.angle_sham(x,y,1,'opaque',5,'role');self.assertAlmostEqual(np.linalg.norm(y),np.linalg.norm(z),places=12);self.assertAlmostEqual(r3.geom_angle(x,y),r3.geom_angle(x,z),places=12);self.assertFalse(np.array_equal(y,z));self.assertTrue(np.array_equal(z,r3.angle_sham(x,y,1,'opaque',5,'role')))
 def test_aligned_permutation_equivariance(self):
  g=np.random.default_rng(5);x=g.normal(size=64);W=g.normal(size=(64,4));p=g.permutation(64);s=np.where(g.random(64)<.5,-1.,1.);xp=x[p]*s;Wp=W[p,:]*s[:,None];self.assertTrue(np.allclose(x@W,xp@Wp,atol=1e-12,rtol=0.))
  e=np.array([.6,-.3,-.2,-.1]);D=x[:,None]*e[None,:];Dp=xp[:,None]*e[None,:];self.assertTrue(np.allclose((W+D)[p,:]*s[:,None],Wp+Dp,atol=1e-12,rtol=0.))
if __name__=='__main__':unittest.main(verbosity=2)

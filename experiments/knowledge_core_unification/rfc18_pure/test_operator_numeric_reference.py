import types,unittest
import numpy as np
from operator_numeric_reference import _fit,_stack,_weighted_loss,Direction,direction,Operator,NumericFixture,endpoint_weight_first,_cue
class Test(unittest.TestCase):
 def test_train_only_weighted_low_rank_residual(self):
  rng=np.random.default_rng(1913);frame=types.SimpleNamespace(dim=8,id='fixed-frame');base=rng.normal(size=(8,2))*.12;decode=rng.normal(size=(2,8))*.2;mat=base@decode;offset=rng.normal(size=8)*.04
  def world(n):
   x=rng.uniform(-1,1,(n,8));y=x+x@mat+offset;return types.SimpleNamespace(values=x,events=tuple(range(n))),types.SimpleNamespace(values=y,events=tuple(range(n)))
  tr=[world(24),world(40)];x,y,w=_stack(tr);self.assertAlmostEqual(float(w[:24].sum()),.5);self.assertAlmostEqual(float(w[24:].sum()),.5)
  dx=y-x;xm=w@x;dm=w@dx;xc=x-xm;dc=dx-dm;root=np.sqrt(w)[:,None];full=_fit(xc*root,dc*root);u,s,_=np.linalg.svd(full,full_matrices=False)
  ds=[direction(frame,u[:,j])for j in range(2)];B=np.column_stack([d.vector for d in ds]);D=_fit((xc@B)*root,dc*root);bias=dm-xm@(B@D);held=[world(128)]
  loss=_weighted_loss(held,lambda q:q+(q@B)@D+bias);dense=_weighted_loss(held,lambda q:q+q@full+dm-xm@full)
  self.assertLess(loss,1e-10);self.assertLess(abs(loss-dense),1e-10);self.assertEqual(direction(frame,-u[:,0]).id,ds[0].id);self.assertFalse(ds[0].vector.flags.writeable)
 def test_actual_ordered_roll_and_factor_equivalence(self):
  frame=types.SimpleNamespace(dim=2,id='frame');d=direction(frame,np.array([1.,0.]));A=np.array([[0.,.5],[0.,0.]]);B=np.array([[0.,0.],[.5,0.]])
  def op(i,mat,mode='dense',dirs=(),gain=1.3,rad=.01):return Operator(i,i,mode,dirs,mat,np.zeros(2),gain,rad,4,0.)
  ops={'a':op('a',A),'b':op('b',B),'factor':op('factor',np.array([[0.,.5]]),'factor',(d.id,))};v=NumericFixture(frame,ops,{d.id:d});x=np.array([[1.,2.]])
  f=v._roll(x,('a','b'));r=v._roll(x,('b','a'));np.testing.assert_array_equal(f[0],(x+x@A)+(x+x@A)@B);self.assertFalse(np.array_equal(f[0],r[0]));self.assertAlmostEqual(f[1],.023);self.assertEqual(f[2:],(8,2));np.testing.assert_array_equal(v._roll(x,('factor','b'))[0],f[0]);self.assertFalse(f[0].flags.writeable)
  bad=NumericFixture(frame,{'a':op('a',A,gain=2.,rad=.3)},{});self.assertIsNone(bad._roll(x,('a','a'))[0]);self.assertIsNone(v._roll(np.array([[8.,8.]]),('a',))[0])
 def test_mixture_weight_first_prior_only(self):
  u=np.array([[2.,1.]]);v=np.array([[0.,-1.]]);future=.75*u+.25*v;target=endpoint_weight_first(u,v,future);self.assertAlmostEqual(target,.75);self.assertAlmostEqual(endpoint_weight_first(v,u,future),.25);self.assertIsNone(endpoint_weight_first(u,u,future))
  frame=types.SimpleNamespace(dim=2,id='f');n=NumericFixture(frame,{},{});self.assertEqual(n._mix_value('action','a','b','positive'),.5)
  m=NumericFixture(frame,{}, {},{('action','a','b','all'):(1.,target),('action','a','b','positive'):(1.,target)})
  self.assertGreater(m._mix_value('action','a','b','positive'),.5);self.assertAlmostEqual(m._mix_value('action','a','b','positive'),(target+2*(target+1)/3)/3)
  self.assertEqual(_cue(None),'missing');self.assertEqual(_cue(-.2),'neutral');self.assertEqual(_cue(.21),'positive');self.assertRaises(ValueError,_cue,float('nan'))
if __name__=='__main__':unittest.main()

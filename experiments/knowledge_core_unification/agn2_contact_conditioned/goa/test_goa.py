import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
import numpy as np
from blue_contact_native.upstream.contact_transport import ContactProjector
from goa import BranchGOA,Receipt,MODES,ANGLE,UPDATE
class Tests(unittest.TestCase):
 def setUp(self):
  self.rng=np.random.default_rng(42);mask=np.arange(7)[:,None]==(np.arange(64)%7)[None,:];self.p=ContactProjector(mask,17);self.w=self.rng.normal(size=(7,64))*mask;self.x=self.rng.normal(size=(2,7,64));self.x[1,2]=self.x[0,2]
 def make(self,m):return BranchGOA(self.p,self.w,'o',m,1)
 def rec(self,i,**kw):
  d=dict(owner='o',ordinal=i,lanes=self.x,pair_key=str(i),branch_gap=np.ones(7),event=np.ones(7,bool));d.update(kw);return Receipt(**d)
 def test_sparse_null(self):
  m=self.make('structural')
  for b in range(7):
   x=self.x[0,b];p=self.p.chart(b);self.assertTrue(np.allclose(m.null(b,x),x-p.T@(p@x),atol=1e-12));self.assertTrue(np.allclose(p@m.null(b,x),0,atol=1e-12))
 def test_matched_budgets_and_unaffected(self):
  for mode in ('random','energy','structural','event'):
   m=self.make(mode);m.observe(self.rec(1));m.settle_epoch();a=m.h.copy();y=m.rotate(self.x[0]);self.assertTrue(np.array_equal(y[2],self.x[0,2]));self.assertTrue(np.allclose(np.linalg.norm(y,axis=1),np.linalg.norm(self.x[0],axis=1),atol=1e-12));self.assertEqual(m.theta[2],0)
   self.assertTrue(np.allclose(m.theta[[0,1,3,4,5,6]],ANGLE));self.assertTrue(np.allclose((m.u*m.h).sum(1),0,atol=1e-12))
   m.observe(self.rec(2,lanes=self.rng.normal(size=(2,7,64))));m.settle_epoch();self.assertTrue(np.allclose((a*m.h).sum(1)[[0,1,3,4,5,6]],np.cos(UPDATE),atol=1e-12))
 def test_fused_projection(self):
  m=self.make('structural');m.observe(self.rec(1));m.settle_epoch();x=self.x[0];ref=self.p.project(m.rotate(x),budget=64).branch_values;got=m.fused_full_budget(x);self.assertTrue(np.allclose(ref,got,atol=2e-7,rtol=0.))
  x=x.copy();x[1]=0;a=np.ones(7,bool);a[1]=False;ref=self.p.project(m.rotate(x,a),active=a,budget=64).branch_values;self.assertTrue(np.allclose(ref,m.fused_full_budget(x,a),atol=2e-7,rtol=0.))
 def test_no_events_abstain(self):
  m=self.make('event');m.observe(self.rec(1,event=np.zeros(7,bool)));m.settle_epoch();self.assertTrue(np.array_equal(m.rotate(self.x[0]),self.x[0]))
 def test_scope_and_order(self):
  m=self.make('structural');m.observe(self.rec(1))
  for r in (self.rec(1),self.rec(2,owner='other'),self.rec(2,pair_key='1')):
   with self.assertRaises(ValueError):m.observe(r)
 def test_inactive(self):
  m=self.make('structural');m.observe(self.rec(1));m.settle_epoch();x=self.x[0].copy();x[1]=0;active=np.ones(7,bool);active[1]=False;self.assertTrue(np.array_equal(m.rotate(x,active)[1],x[1]))
  with self.assertRaises(ValueError):m.rotate(self.x[0],active)
if __name__=='__main__':unittest.main()

import itertools,random,unittest
from fractions import Fraction as F
import numpy as np
from .lattice import Q,options,optimize,parity_certificate,interval,solve
class Tests(unittest.TestCase):
 def test_actual_type_parity_superset(self):
  b=np.float32(16223769/2**30);a,info=options(b,60769,60997);self.assertEqual(a,[]);self.assertEqual(info['candidate_count'],229);self.assertTrue(info['parity_certificate']['all_integer_candidates_refused']);self.assertEqual(info['parity_certificate']['base_fine_units']%2,1);self.assertEqual(info['parity_certificate']['q22_step_fine_units'],256)
  for u in range(60769,60998):
   v=np.float32(u)/np.float32(Q);self.assertNotEqual(np.float32(np.float32(b+v)-b),v)
 def test_parity_certificate_does_not_overreach_binade(self):
  b=np.float32(16223769/2**30);a,info=options(b,65530,65540);self.assertIsNone(info['parity_certificate']);q=[u for u in range(65530,65541) if np.float32(np.float32(b+np.float32(u)/np.float32(Q))-b)==np.float32(u)/np.float32(Q)];self.assertEqual(a,q)
 def test_exact_same_total_then_nonincrease_exhaustive(self):
  rng=random.Random(618)
  for _ in range(100):
   opts=[sorted(set(rng.randrange(1,9) for _ in range(rng.randrange(1,5)))) for _ in range(rng.randrange(1,5))];cost=[{u:F((u-rng.randrange(1,9))**2,11) for u in x} for x in opts];target=rng.randrange(1,33);allc=[]
   for us in itertools.product(*opts):
    if sum(us)<=target:allc.append((sum(us),sum((c[u] for c,u in zip(cost,us)),F(0)),us))
   out=optimize(opts,cost,target)
   if not allc:self.assertFalse(out['same_total_feasible']);self.assertFalse(out['nonincrease_feasible']);continue
   best=min(allc,key=lambda x:(-x[0],x[1],x[2]));self.assertEqual(out['total_units'],best[0]);self.assertEqual(tuple(out['units']),best[2]);self.assertEqual(out['same_total_feasible'],best[0]==target);self.assertEqual(out['objective_squared_literal_error'],[best[1].numerator,best[1].denominator])
 def test_explicit_same_total_candidate_old_target_unchanged(self):
  a=np.zeros(4,'f4');q=np.array([.125,0,.0625,0],'f4');old=q.tobytes();ch=[dict(electrode=0,branch=3,fact=[1,0],gain=1.,value=.125),dict(electrode=2,branch=4,fact=[1,1],gain=1.,value=.0625)];u=int(float(q.sum())*Q);out=solve(a,q,ch,1.,2e-5,u,u+100);self.assertEqual(out['status'],'exact_identical_total_candidate');self.assertEqual(out['nominal_candidate']['new_current_units'],u);self.assertEqual(out['nominal_candidate']['max_nominal_source_error'],0);self.assertFalse(out['nominal_candidate']['physical_authority']);self.assertEqual(q.tobytes(),old);self.assertTrue(out['old_radius16_unchanged'])
 def test_bound_unknown_not_nearest_guess(self):
  oo,info=options(np.float32(0.),10,200,max_options=10);self.assertIsNone(oo);self.assertEqual(info['status'],'bounded_unknown');out=optimize([[1,2],[3,4]],[{1:F(0),2:F(1)},{3:F(0),4:F(1)}],5,transition_cap=1);self.assertIsNone(out['same_total_feasible']);self.assertIsNone(out['units']);self.assertEqual(out['status'],'bounded_unknown')
 def test_literal_nominal_interval_stricter_than_generous(self):
  a=interval(100000,F(1),F(100000,Q),F(1,50000),F(1,100000));b=interval(100000,F(1),F(100000,Q),F(1,50000),F(1,100000),generous=True);self.assertLess(b[0],a[0]);self.assertGreater(b[1],a[1]);
 def test_bad_mapping_and_budget_refuse(self):
  a=np.zeros(4,'f4');q=np.array([.125,0,.0625,0],'f4');ch=[dict(electrode=0,branch=3,fact=[1,0],gain=1.,value=.125),dict(electrode=0,branch=4,fact=[1,1],gain=1.,value=.0625)];u=int(float(q.sum())*Q)
  with self.assertRaises(ValueError):solve(a,q,ch,1.,2e-5,u,u+100)
  ch[1]['electrode']=2
  with self.assertRaises(ValueError):solve(a,q,ch,1.,2e-5,u,u-1)
if __name__=='__main__':unittest.main()

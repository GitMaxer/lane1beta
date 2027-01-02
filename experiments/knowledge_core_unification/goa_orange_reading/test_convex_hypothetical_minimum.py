import unittest
from fractions import Fraction as F
import numpy as np
from .convex_hypothetical_minimum import facet_argmin,float_barycentric,minimum_points
from .joint_source_model import run_joint_source_model,TriangleProducer,D,FACES,center_model
from .missing_ambiguity_witness import direct_robust_oracle,validate_constructive_pairs
from ..goa_orange_integration.directed_score_bounds import triangle_extrema,PreparedDirectedScore,_poly
from ..goa_orange_geometry.progressive_model_precision import encode

class ConvexHypotheticalTests(unittest.TestCase):
 def test_exact_argmin_interior_edge_corner_degenerate(self):
    v=((F(0),F(0)),(F(1),F(0)),(F(0),F(1)))
    r=facet_argmin(v,(F(1),F(1)),(F(-2,5),F(-2,5)));self.assertEqual(r.location,'interior');self.assertEqual(r.barycentric,(F(3,5),F(1,5),F(1,5)))
    r=facet_argmin(v,(F(1),F(1)),(F(-2),F(-2)));self.assertEqual(r.location,'edge');self.assertEqual(r.barycentric,(F(0),F(1,2),F(1,2)))
    r=facet_argmin(v,(F(0),F(0)),(F(1),F(1)));self.assertEqual(r.location,'corner')
    r=facet_argmin(v,(F(1),F(0)),(F(-1),F(0)));self.assertEqual(r.score,F(-1,4))
    rng=np.random.default_rng(3401)
    for n in range(120):
      scale=F(1,10**40)if n%4==0 else F(10**40)if n%4==1 else F(1)
      a=tuple(F(int(z))*scale for z in rng.integers(0,20,2));l=tuple(F(int(z))*scale for z in rng.integers(-20,20,2));r=facet_argmin(v,a,l)
      self.assertEqual(r.score,triangle_extrema(v,a,l)[0]);self.assertEqual(sum(r.barycentric),1);self.assertTrue(all(z>=0 for z in r.barycentric));z=float_barycentric(r.barycentric);self.assertAlmostEqual(sum(z),1.);self.assertTrue(all(0<=q<=1 for q in z))
      point=tuple(sum(r.barycentric[i]*v[i][j]for i in range(3))for j in range(2));self.assertEqual(_poly(point,a,l),r.score)
 def test_equal_corner_interior_positive_proof(self):
    n=3;p=np.full((n,FACES,3),1/3);p[:,0]=np.nan
    x=np.zeros(D);mean=np.zeros(D);scale=np.ones(D);theta=np.zeros(D*D+D);theta[-D:-D+2]=1.;planes=encode(theta,'column');av=np.ones(n,bool)
    kw=dict(source_view='source',target_view='target',budget_bits=n*FACES*2*8,policy='joint',coarse_depth=3,witness_policy='periodic4')
    a=run_joint_source_model(x,mean,scale,planes,TriangleProducer(p),**kw,witness_engine='gated_exclusion')
    b=run_joint_source_model(x,mean,scale,planes,TriangleProducer(p),**kw,witness_engine='gated_interior')
    self.assertFalse(a.irreducible_missing_witness);self.assertTrue(b.irreducible_missing_witness);self.assertIsNone(b.winner);self.assertEqual(b.witness_interior_proofs,1);self.assertEqual(b.witness_interior_locations[0],'interior');self.assertLess(b.transport_bytes,a.transport_bytes)
    self.assertIsNone(direct_robust_oracle(x,theta,p,mean,scale,av,'source','target').winner)
    g=validate_constructive_pairs(p,np.isfinite(p).all(-1),x,theta,mean,scale,b.witness_best_vertices,b.witness_worst_vertices,b.witness_pairs,'source','target',best_points=b.witness_best_points)
    self.assertTrue(all(v>=l>0. for v,(_,_,l)in zip(g,b.witness_pairs,strict=True)))
    self.assertAlmostEqual(b.witness_best_points[0][0],1/3,places=14)
 def test_robust_despite_missing_and_corner_incumbent(self):
    p=np.full((2,FACES,3),1/3);p[:,0]=np.nan;p[0,1]=[1.,0.,0.];p[1,1]=[0.,1.,0.]
    x=np.zeros(D);x[0]=1.;m=np.zeros(D);s=np.ones(D);t=np.zeros(D*D+D);t[2]=8.;t[-D:-D+2]=.01;pl=encode(t,'column')
    kw=dict(source_view='source',target_view='target',budget_bits=2*FACES*2*4,policy='joint',coarse_depth=3,witness_policy='periodic4')
    a=run_joint_source_model(x,m,s,pl,TriangleProducer(p),**kw,witness_engine='gated_exclusion');b=run_joint_source_model(x,m,s,pl,TriangleProducer(p),**kw,witness_engine='gated_interior')
    self.assertEqual(a.winner,b.winner);self.assertEqual(b.winner,0);self.assertFalse(b.irreducible_missing_witness)
    p[:,1]=[1.,0.,0.];t=np.zeros(D*D+D);t[0]=1.;pl=encode(t,'column')
    a=run_joint_source_model(x,m,s,pl,TriangleProducer(p),**kw,witness_engine='gated_exclusion');b=run_joint_source_model(x,m,s,pl,TriangleProducer(p),**kw,witness_engine='gated_interior')
    self.assertTrue(a.irreducible_missing_witness);self.assertEqual(a.witness_pairs,b.witness_pairs);self.assertEqual(b.witness_interior_attempts,0)
 def test_invalid_hypothetical_point_refused(self):
    n=2;p=np.full((n,FACES,3),1/3);p[:,0]=np.nan
    pts=tuple((1.,1.,-1.)for _ in range(FACES));x=np.zeros(D);t=np.zeros(D*D+D);m=np.zeros(D);s=np.ones(D)
    with self.assertRaises(ValueError):validate_constructive_pairs(p,np.isfinite(p).all(-1),x,t,m,s,(0,)*FACES,(1,)*FACES,((0,1,.1),),'source','target',best_points=pts)

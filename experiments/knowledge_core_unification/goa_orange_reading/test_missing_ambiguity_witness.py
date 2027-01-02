import unittest
import numpy as np
from .missing_ambiguity_witness import prove_irreducible,direct_robust_oracle,validate_constructive_pairs
from .joint_source_model import TriangleProducer,run_joint_source_model,center_model
from .test_joint_source_model import truth_score,audit
from ..goa_orange_integration.directed_score_bounds import PreparedDirectedScore
from ..goa_orange_integration.triangular_facet_geometry import triangular_envelope
from ..goa_orange_geometry.progressive_model_precision import encode,D

class MissingAmbiguityWitnessTests(unittest.TestCase):
 def test_constructive_opposite_worlds_and_saved_reads(self):
    n=3;p=np.full((n,6,3),1/3,dtype=np.float64);actual=p.copy();actual[:,0]=np.eye(3);p[:,0]=np.nan
    x=np.zeros(D);x[0]=1.;m=np.zeros(D);s=np.ones(D);t=np.zeros(D*D+D);t[0]=1.
    planes=encode(t,'column');known=np.isfinite(p).all(-1);available=np.ones(n,bool)
    base=run_joint_source_model(x,m,s,planes,TriangleProducer(p),source_view='source',target_view='target',budget_bits=n*6*2*8,policy='joint',coarse_depth=3)
    r=run_joint_source_model(x,m,s,planes,TriangleProducer(p),source_view='source',target_view='target',budget_bits=n*6*2*8,policy='joint',coarse_depth=3,witness_policy='initial')
    self.assertTrue(r.irreducible_missing_witness);self.assertEqual(r.status,'irreducible_missing_cell_ambiguity');self.assertEqual(len(r.witness_pairs),n)
    self.assertIsNone(r.winner);self.assertEqual(r.cell_bits,r.initial_cell_bits);self.assertEqual(r.model_rounds,0);self.assertEqual(r.witness_checks,1)
    self.assertGreater(r.witness_local_numeric_bytes,0);self.assertLess(r.transport_bytes,base.transport_bytes);self.assertIsNone(base.winner)
    gaps=validate_constructive_pairs(p,known,x,t,m,s,r.witness_best_vertices,r.witness_worst_vertices,r.witness_pairs,'source','target');self.assertTrue(all(g>0. for g in gaps))
    self.assertIsNone(direct_robust_oracle(x,t,p,m,s,available,'source','target').winner)
    audit(self,r,truth_score(t,x,actual,m,s))
    self.assertEqual(len(set(i for i,j,g in r.witness_pairs)),n)
    self.assertTrue(all(i!=j and g>0. for i,j,g in r.witness_pairs))

 def test_robust_winner_despite_missing_and_partial_fallback(self):
    p=np.full((2,6,3),1/3,dtype=np.float64);p[:,0]=np.nan;p[0,1]=[1.,0.,0.];p[1,1]=[0.,1.,0.]
    x=np.zeros(D);x[0]=1.;m=np.zeros(D);s=np.ones(D);t=np.zeros(D*D+D);t[0]=.01;t[2]=8.
    planes=encode(t,'column');known=np.isfinite(p).all(-1);available=np.ones(2,bool)
    direct=direct_robust_oracle(x,t,p,m,s,available,'source','target');self.assertEqual(direct.winner,0)
    # No proof of every candidate losing under current coarse cells.
    theta,rad=planes.decode(np.full(D+1,8));prep=PreparedDirectedScore(center_model(theta,'source','target'),x,m,s)
    cells=tuple(triangular_envelope(z,np.zeros(6,dtype=int))for z in p)
    w=prove_irreducible(prep,x,theta,rad,planes.max_ref,cells,known,available);self.assertFalse(w.certified)
    a=run_joint_source_model(x,m,s,planes,TriangleProducer(p),source_view='source',target_view='target',budget_bits=2*6*2*4,policy='joint',coarse_depth=3)
    r=run_joint_source_model(x,m,s,planes,TriangleProducer(p),source_view='source',target_view='target',budget_bits=2*6*2*4,policy='joint',coarse_depth=3,witness_policy='periodic4')
    self.assertEqual(r.winner,0);self.assertEqual(r.winner,a.winner);self.assertFalse(r.irreducible_missing_witness);self.assertEqual(r.actions,a.actions)

 def test_full_no_witness_zero_and_model_uncertainty(self):
    rng=np.random.default_rng(2901);n=4;p=rng.dirichlet(np.ones(3),size=(n,6));x=rng.normal(size=D);m=np.zeros(D);s=np.ones(D);t=np.r_[rng.normal(size=D*D),rng.random(D)];planes=encode(t,'column')
    a=run_joint_source_model(x,m,s,planes,TriangleProducer(p),source_view='source',target_view='target',budget_bits=n*6*2*4,policy='joint',coarse_depth=3)
    r=run_joint_source_model(x,m,s,planes,TriangleProducer(p),source_view='source',target_view='target',budget_bits=n*6*2*4,policy='joint',coarse_depth=3,witness_policy='periodic4')
    self.assertEqual(r.witness_checks,0);self.assertEqual(r.actions,a.actions);self.assertEqual(r.transport_bytes,a.transport_bytes);self.assertEqual(r.shared_gap_lower,a.shared_gap_lower)
    q=p.copy();q[:,0]=np.nan;known=np.isfinite(q).all(-1);avail=np.ones(n,bool)
    zero=np.zeros(D*D+D);prep=PreparedDirectedScore(center_model(zero,'source','target'),x,m,s)
    cells=tuple(triangular_envelope(z,np.where(k,3,0).astype(int))for z,k in zip(q,known))
    w=prove_irreducible(prep,x,zero,np.zeros(D+1),0.,cells,known,avail);self.assertFalse(w.certified)
    wide=prove_irreducible(prep,x,zero,np.ones(D+1)*100,100.,cells,known,avail);self.assertFalse(wide.certified)
    av=avail.copy();av[-1]=False
    r=run_joint_source_model(x,m,s,planes,TriangleProducer(q,av),source_view='source',target_view='target',budget_bits=n*6*2*4,policy='joint',coarse_depth=3,witness_policy='periodic4')
    self.assertEqual(r.witness_checks,0);self.assertIsNone(r.winner);self.assertEqual(r.status,'unavailable_candidate')

 def test_direct_oracle_and_uniform_model_corner_witness(self):
    rng=np.random.default_rng(2911);checks=0
    for _ in range(12):
      n=4;p=rng.dirichlet(np.ones(3),size=(n,6));actual=p.copy();p[:,0]=np.nan
      x=np.zeros(D);x[0]=1.;m=np.zeros(D);s=np.ones(D);center=np.zeros(D*D+D);center[0]=2.;center[-D:]=.1;rad=np.full(D+1,.002);known=np.isfinite(p).all(-1);avail=np.ones(n,bool)
      prep=PreparedDirectedScore(center_model(center,'source','target'),x,m,s)
      cells=tuple(triangular_envelope(z,np.where(k,2,0).astype(int))for z,k in zip(p,known))
      w=prove_irreducible(prep,x,center,rad,2.1,cells,known,avail);self.assertTrue(w.certified)
      for j in range(8):
        t=center+np.r_[(rng.choice((-1.,1.),size=(D,D))*rad[:-1][None]).ravel(),rng.choice((-1.,1.),size=D)*rad[-1]]
        oracle=direct_robust_oracle(x,t,p,m,s,avail,'source','target');self.assertIsNone(oracle.winner)
        real=truth_score(t,x,actual,m,s);self.assertTrue(np.all(np.asarray(oracle.lower)<=real));self.assertTrue(np.all(real<=np.asarray(oracle.upper)))
        g=validate_constructive_pairs(p,known,x,t,m,s,w.best_vertices,w.worst_vertices,w.pairs,'source','target');self.assertTrue(all(v>0. for v in g));checks+=len(g)
    self.assertEqual(checks,384)

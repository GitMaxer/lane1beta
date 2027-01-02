import unittest
import numpy as np
from .independent_witness_gate import center_gate,independent_witness_pairs,distinct_min_upper
from .cross_witness_bounds import cross_witness_gaps
from .joint_source_model import run_joint_source_model,TriangleProducer,D,FACES
from .missing_ambiguity_witness import validate_constructive_pairs
from ..goa_orange_geometry.progressive_model_precision import encode

class IndependentGateTests(unittest.TestCase):
 def test_gates_sufficient_against_exact_cross(self):
    rng=np.random.default_rng(3101);neg=pos=fall=0
    for n in (2,3,7,32,128):
     for mode in ('negative','positive','fallback','tiny','zero','large','tie'):
      a=1e-250 if mode=='tiny'else 1e5 if mode=='large'else 0. if mode=='zero'else 1.
      x=rng.uniform(-a,a,D);theta=rng.uniform(-a,a,D*D+D);rad=rng.uniform(0.,a,D+1)
      lo=rng.uniform(-a,a,(2*n,D));hi=lo+rng.uniform(0.,a,(2*n,D));L=rng.uniform(-a,a,2*n);H=L+rng.uniform(0.,a,2*n);fw=rng.uniform(0.,a,(2*n,FACES))
      if mode=='negative':L[:n]=-100.;H[:n]=-90.;L[n:]=10.;H[n:]=20.
      elif mode=='positive':L[:n]=100.;H[:n]=110.;L[n:]=-100.;H[n:]=-90.;rad*=.001
      elif mode=='fallback':L[:n]=.01;H[:n]=.02;L[n:]=-.02;H[n:]=-.01;rad[:]=10.
      elif mode=='tie':lo[n:]=lo[:n];hi[n:]=hi[:n];L[n:]=L[:n];H[n:]=H[:n]
      gap=cross_witness_gaps(x,theta,rad,a,L,H,fw,lo,hi);off=~np.eye(n,dtype=bool);complete=bool(np.all(np.any((gap>0)&off,axis=1)))
      if not center_gate(L,H):
        self.assertFalse(complete);neg+=1
      else:
        pairs=independent_witness_pairs(x,theta,rad,a,L,H,lo,hi)
        for i,j,g in pairs:self.assertTrue(i!=j and 0.<g<=gap[i,j])
        if len(pairs)==n:self.assertTrue(complete);pos+=1
        else:fall+=1
    self.assertGreaterEqual(neg,5);self.assertGreaterEqual(pos,5);self.assertGreaterEqual(fall,5)
 def test_distinct_stable_tie(self):
    ids,h=distinct_min_upper(np.array([1.,1.,2.,3.]));self.assertEqual(tuple(ids),(1,0,0,0));self.assertEqual(tuple(h),(1.,1.,1.,1.))
 def test_actual_runner_proof_and_schedule(self):
    rng=np.random.default_rng(3103);n=4;x=np.zeros(D);x[0]=1.;m=np.zeros(D);s=np.ones(D);t=np.zeros(D*D+D);t[0]=1.;planes=encode(t,'column')
    p=rng.dirichlet(np.ones(3),size=(n,6));neg=pos=fall=0
    for mask in ('full','one','all','unavailable'):
      q=p.copy();av=np.ones(n,bool)
      if mask=='one':q[0,0]=np.nan
      elif mask=='all':q[:,0]=np.nan
      elif mask=='unavailable':av[0]=False
      for policy in ('initial','periodic4'):
        kw=dict(source_view='source',target_view='target',budget_bits=n*6*2*4,policy='joint',coarse_depth=3,witness_policy=policy)
        a=run_joint_source_model(x,m,s,planes,TriangleProducer(q,av),**kw,witness_engine='cross')
        b=run_joint_source_model(x,m,s,planes,TriangleProducer(q,av),**kw,witness_engine='gated')
        for k in ('status','winner','possible','shared_gap_lower','actions','transport_bytes','depths','codes','irreducible_missing_witness','witness_checks','witness_center_evaluations','witness_hypothetical_packet_bytes'):
          self.assertEqual(getattr(a,k),getattr(b,k),k)
        self.assertLessEqual(b.witness_pair_evaluations,a.witness_pair_evaluations)
        self.assertEqual(b.witness_checks,b.witness_negative_gates+b.witness_positive_gates+b.witness_fallback_gates)
        neg+=b.witness_negative_gates;pos+=b.witness_positive_gates;fall+=b.witness_fallback_gates
        if b.irreducible_missing_witness:
          g=validate_constructive_pairs(q,np.isfinite(q).all(-1),x,t,m,s,b.witness_best_vertices,b.witness_worst_vertices,b.witness_pairs,'source','target');self.assertTrue(all(v>0. for v in g))
        if mask in ('full','unavailable'):self.assertEqual(b.witness_checks,0)
    self.assertGreater(neg+pos,0);self.assertGreater(pos,0)

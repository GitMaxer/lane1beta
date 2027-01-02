import unittest
import numpy as np
from .cross_witness_bounds import cross_witness_gaps
from .joint_source_model import combined_bounds,TriangleProducer,run_joint_source_model,D,FACES
from ..goa_orange_geometry.progressive_model_precision import encode

class CrossWitnessTests(unittest.TestCase):
 def test_exact_cross_slice_random_and_extremes(self):
    rng=np.random.default_rng(3001);count=0
    for n in (2,3,7,17,64,128):
     for mode in ('ordinary','tiny','zero','large','tie'):
      a=1e-250 if mode=='tiny'else 1e5 if mode=='large'else 0. if mode=='zero'else 1.
      x=rng.uniform(-a,a,D);theta=rng.uniform(-a,a,D*D+D);rad=rng.uniform(0.,a,D+1)
      lo=rng.uniform(-a,a,(2*n,D));hi=lo+rng.uniform(0.,a,(2*n,D));L=rng.uniform(-a,a,2*n);H=L+rng.uniform(0.,a,2*n);fw=rng.uniform(0.,a,(2*n,FACES))
      if mode=='tie':
       lo[n:]=lo[:n];hi[n:]=hi[:n];L[n:]=L[:n];H[n:]=H[:n]
      args=(x,theta,rad,a,L,H,fw,lo,hi)
      old=np.asarray(combined_bounds(*args,np.ones(2*n,bool)).shared_gap_lower)[:n,n:]
      new=cross_witness_gaps(*args)
      self.assertEqual(old.tobytes(),new.tobytes());count+=n*n
    self.assertEqual(count,5*sum(n*n for n in (2,3,7,17,64,128)))
 def test_runner_parity_complete_failed_and_skipped(self):
    rng=np.random.default_rng(3003);n=4;x=np.zeros(D);x[0]=1.;m=np.zeros(D);s=np.ones(D);t=np.zeros(D*D+D);t[0]=1.;planes=encode(t,'column')
    p=rng.dirichlet(np.ones(3),size=(n,6))
    for mask in ('full','one','all','unavailable'):
      q=p.copy();av=np.ones(n,bool)
      if mask=='one':q[0,0]=np.nan
      elif mask=='all':q[:,0]=np.nan
      elif mask=='unavailable':av[0]=False
      for policy in ('initial','periodic4'):
        kw=dict(source_view='source',target_view='target',budget_bits=n*6*2*4,policy='joint',coarse_depth=3,witness_policy=policy)
        a=run_joint_source_model(x,m,s,planes,TriangleProducer(q,av),**kw,witness_engine='square')
        b=run_joint_source_model(x,m,s,planes,TriangleProducer(q,av),**kw,witness_engine='cross')
        for k in ('status','winner','possible','shared_gap_lower','actions','transport_bytes','depths','codes','witness_pairs','witness_best_vertices','witness_worst_vertices','witness_checks','witness_partial_max','witness_center_evaluations','witness_hypothetical_packet_bytes'):
          self.assertEqual(getattr(a,k),getattr(b,k),k)
        self.assertEqual(a.witness_pair_evaluations,4*b.witness_pair_evaluations)
        self.assertEqual(a.witness_local_numeric_bytes-b.witness_local_numeric_bytes,24*n*n*a.witness_checks)
        if mask in ('full','unavailable'):self.assertEqual(a.witness_checks,0)
 def test_unsupported_cross_rejected(self):
    n=2;zero=np.zeros((2*n,D));L=np.zeros(2*n);fw=np.zeros((2*n,FACES));args=(np.zeros(D),np.zeros(D*D+D),np.full(D+1,1e8),1.,L,L,fw,zero,zero)
    with self.assertRaises(ValueError):cross_witness_gaps(*args)

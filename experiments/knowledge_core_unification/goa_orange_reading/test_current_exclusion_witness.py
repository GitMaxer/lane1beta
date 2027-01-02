import unittest
import numpy as np
from .cross_witness_bounds import cross_witness_gaps,rectangular_witness_gaps
from .independent_witness_gate import rectangular_center_gate,rectangular_independent_pairs
from .current_exclusion_witness import make_current_exclusions,verify_current_exclusions
from .joint_source_model import run_joint_source_model,TriangleProducer,center_model,coordinate_box,combined_bounds,D,FACES
from .missing_ambiguity_witness import direct_robust_oracle,validate_constructive_pairs
from ..goa_orange_geometry.progressive_model_precision import encode
from ..goa_orange_integration.triangular_facet_geometry import triangular_envelope
from ..goa_orange_integration.fast_directed_score_bounds import fast_bounds
from ..goa_orange_integration.directed_score_bounds import PreparedDirectedScore

class CurrentExclusionTests(unittest.TestCase):
 def test_rectangular_bitwise_cross_and_gate(self):
    rng=np.random.default_rng(3301);checks=0
    for n in (2,7,32,128):
      for m in (1,max(1,n//2),n):
        ids=tuple(sorted(map(int,rng.choice(n,m,replace=False))))
        for mode in ('random','tiny','large','tie'):
          a=1e-250 if mode=='tiny'else 1e5 if mode=='large'else 1.;x=rng.uniform(-a,a,D);theta=rng.uniform(-a,a,D*D+D);rad=rng.uniform(0.,a,D+1)
          lo=rng.uniform(-a,a,(2*n,D));hi=lo+rng.uniform(0.,a,(2*n,D));L=rng.uniform(-a,a,2*n);H=L+rng.uniform(0.,a,2*n);fw=rng.uniform(0.,a,(2*n,FACES))
          if mode=='tie':lo[n:]=lo[:n];hi[n:]=hi[:n];L[n:]=L[:n];H[n:]=H[:n]
          full=cross_witness_gaps(x,theta,rad,a,L,H,fw,lo,hi);rows=list(ids)+list(range(n,2*n))
          rect=rectangular_witness_gaps(x,theta,rad,a,L[rows],H[rows],fw[rows],lo[rows],hi[rows],m)
          self.assertEqual(full[list(ids)].tobytes(),rect.tobytes());checks+=m*n
          complete=all(any(rect[r,j]>0 for j in range(n)if j!=i)for r,i in enumerate(ids))
          if not rectangular_center_gate(L[rows],H[rows],ids):self.assertFalse(complete)
          for i,j,g in rectangular_independent_pairs(x,theta,rad,a,L[rows],H[rows],lo[rows],hi[rows],ids):self.assertTrue(i!=j and 0.<g<=rect[ids.index(i),j])
    self.assertGreater(checks,100000)
 def test_actual_proof_current_and_hypothetical(self):
    n=3;p=np.full((n,FACES,3),1/3);p[:2,0]=np.nan;p[:2,1]=[1.,0.,0.];p[2,1]=[0.,1.,0.]
    x=np.zeros(D);x[0]=1.;mean=np.zeros(D);scale=np.ones(D);theta=np.zeros(D*D+D);theta[0]=1.;theta[2]=8.;planes=encode(theta,'column')
    kw=dict(source_view='source',target_view='target',budget_bits=n*FACES*2*8,policy='joint',coarse_depth=3,witness_policy='periodic4')
    a=run_joint_source_model(x,mean,scale,planes,TriangleProducer(p),**kw,witness_engine='gated_reuse')
    b=run_joint_source_model(x,mean,scale,planes,TriangleProducer(p),**kw,witness_engine='gated_exclusion')
    self.assertTrue(b.irreducible_missing_witness);self.assertIsNone(b.winner);self.assertTrue(b.witness_current_pairs);self.assertGreater(b.witness_excluded_rows,0)
    self.assertEqual(len(b.witness_pairs),n);self.assertLessEqual(b.transport_bytes,a.transport_bytes)
    self.assertIsNone(direct_robust_oracle(x,theta,p,mean,scale,np.ones(n,bool),'source','target').winner)
    g=validate_constructive_pairs(p,np.isfinite(p).all(-1),x,theta,mean,scale,b.witness_best_vertices,b.witness_worst_vertices,b.witness_pairs,'source','target')
    self.assertTrue(all(v>=l>0. for v,(_,_,l)in zip(g,b.witness_pairs,strict=True)))
 def test_current_pin_refuses_change_tamper(self):
    n=3;p=np.full((n,FACES,3),1/3);p[:2,0]=np.nan;p[:2,1]=[1.,0.,0.];p[2,1]=[0.,1.,0.]
    known=np.isfinite(p).all(-1);av=np.ones(n,bool);x=np.zeros(D);x[0]=1.;mean=np.zeros(D);scale=np.ones(D);theta=np.zeros(D*D+D);theta[0]=1.;theta[2]=8.;rad=np.zeros(D+1)
    prep=PreparedDirectedScore(center_model(theta,'source','target'),x,mean,scale)
    cells=tuple(triangular_envelope(z,np.where(k,3,0).astype(int))for z,k in zip(p,known));d=np.array([c.depths for c in cells]);c=np.array([z.codes for z in cells])
    b=fast_bounds(prep,cells);lo,hi=coordinate_box(prep,cells);bound=combined_bounds(x,theta,rad,8.,b.lower,b.upper,b.facet_width,lo,hi,av)
    ctx=make_current_exclusions(bound,prep,x,theta,rad,8.,(d,c),known,av,'source','target')
    po,pairs,_=verify_current_exclusions(ctx,prep,x,theta,rad,8.,(d,c),known,av,'source','target');self.assertEqual(po,bound.possible);self.assertTrue(pairs)
    bad=d.copy();bad[0,1]+=1
    with self.assertRaises(ValueError):verify_current_exclusions(ctx,prep,x,theta,rad,8.,(bad,c),known,av,'source','target')
    with self.assertRaises(ValueError):verify_current_exclusions(ctx,prep,x,theta,rad+.01,8.,(d,c),known,av,'source','target')
    with self.assertRaises(ValueError):verify_current_exclusions(ctx,prep,x+.01,theta,rad,8.,(d,c),known,av,'source','target')
    with self.assertRaises(ValueError):verify_current_exclusions(ctx,prep,x,theta,rad,8.,(d,c),known,av,'other','target')
    badav=av.copy();badav[0]=False
    with self.assertRaises(ValueError):verify_current_exclusions(ctx,prep,x,theta,rad,8.,(d,c),known,badav,'source','target')
    object.__setattr__(ctx,'gap_bytes',b'\0'*len(ctx.gap_bytes))
    with self.assertRaises(ValueError):verify_current_exclusions(ctx,prep,x,theta,rad,8.,(d,c),known,av,'source','target')
 def test_robust_winner_and_skip(self):
    p=np.full((2,FACES,3),1/3);p[:,0]=np.nan;p[0,1]=[1.,0.,0.];p[1,1]=[0.,1.,0.]
    x=np.zeros(D);x[0]=1.;mean=np.zeros(D);scale=np.ones(D);theta=np.zeros(D*D+D);theta[0]=.01;theta[2]=8.;planes=encode(theta,'column')
    r=run_joint_source_model(x,mean,scale,planes,TriangleProducer(p),source_view='source',target_view='target',budget_bits=2*FACES*2*4,policy='joint',coarse_depth=3,witness_policy='periodic4',witness_engine='gated_exclusion')
    self.assertEqual(r.winner,0);self.assertFalse(r.irreducible_missing_witness)

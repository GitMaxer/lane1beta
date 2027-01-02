import unittest
import numpy as np
from .reviewed_witness_vertices import reviewed_synthetic,reviewed_fast_bounds,reviewed_coordinate_box,patch_reviewed_best,merge_center_rows,merge_coordinate_rows
from .current_exclusion_witness import make_current_exclusions,prove_current_exclusion
from .reuse_convex_witness import prove_reused_fallback
from .convex_hypothetical_minimum import minimum_points
from .joint_source_model import run_joint_source_model,TriangleProducer,center_model,coordinate_box,combined_bounds,D,FACES
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from ..goa_orange_integration.fast_directed_score_bounds import fast_bounds
from ..goa_orange_integration.directed_score_bounds import PreparedDirectedScore
from ..goa_orange_geometry.progressive_model_precision import encode

class ReusedConvexTests(unittest.TestCase):
 def test_patch_exact_row_merge_random_and_scope(self):
    rng=np.random.default_rng(3501);count=0
    for n in (2,7,32,128):
      for mode in ('all','some','one','none'):
        k=rng.random((n,FACES))>.4
        if mode=='all':k[:,0]=False
        if mode=='one':k[:,0]=True;k[0,0]=False
        d=np.where(k,rng.integers(0,17,(n,FACES)),0);c=np.array([[int(rng.integers(0,1<<(2*int(z))))for z in row]for row in d],np.int64)
        cells=tuple(TriangleEnvelope(tuple(map(int,x)),tuple(map(int,y)),engine='vectorized')for x,y in zip(d,c,strict=True))
        ids=tuple(range(n))if mode=='all'else tuple(sorted(map(int,rng.choice(n,max(1,n//2),replace=False))))
        best=tuple(map(int,rng.integers(0,3,FACES)));worst=tuple(map(int,rng.integers(0,3,FACES)));pts=[tuple(float(j==i)for j in range(3))for i in best]
        if mode!='none':pts[0]=(1/3,1/3,1/3)
        if mode in ('all','some'):pts[3]=(0.,.5,.5)
        pts=tuple(pts)
        base=reviewed_synthetic(cells,k,best,worst,d,c,worst_ids=ids)
        full=reviewed_synthetic(cells,k,best,worst,d,c,worst_ids=ids,best_points=pts)
        rows,patch=patch_reviewed_best(base,k,ids,best,pts)
        theta=np.r_[rng.normal(size=D*D),rng.random(D)];prep=PreparedDirectedScore(center_model(theta,'source','target'),rng.normal(size=D),rng.normal(size=D),rng.uniform(.1,2,D))
        if patch is None:
          self.assertEqual(base.vertices.tobytes(),full.vertices.tobytes());self.assertEqual(base.packets,full.packets);self.assertEqual(rows,());continue
        v=base.vertices.copy();v[list(rows)]=patch.vertices;pk=list(base.packets)
        for i,z in zip(rows,patch.packets,strict=True):pk[i]=z
        self.assertEqual(v.tobytes(),full.vertices.tobytes());self.assertEqual(tuple(pk),full.packets)
        a=merge_center_rows(reviewed_fast_bounds(prep,base),reviewed_fast_bounds(prep,patch),rows);b=reviewed_fast_bounds(prep,full)
        self.assertEqual(a,b)
        for aa,bb in zip(merge_coordinate_rows(reviewed_coordinate_box(prep,base),reviewed_coordinate_box(prep,patch),rows),reviewed_coordinate_box(prep,full),strict=True):self.assertEqual(aa.tobytes(),bb.tobytes())
        if mode=='one':self.assertEqual(len(rows),1)
        count+=len(rows)
    self.assertGreater(count,100)
 def test_retained_tamper_and_current_identity(self):
    n=3;p=np.full((n,FACES,3),1/3);p[:,0]=np.nan;k=np.isfinite(p).all(-1);av=np.ones(n,bool);x=np.zeros(D);t=np.zeros(D*D+D);t[-D:-D+2]=1.;rad=np.zeros(D+1);prep=PreparedDirectedScore(center_model(t,'source','target'),x,np.zeros(D),np.ones(D))
    cells=tuple(triangular_envelope(z,np.where(a,3,0).astype(int))for z,a in zip(p,k));d=np.array([c.depths for c in cells]);c=np.array([z.codes for z in cells])
    b=fast_bounds(prep,cells);lo,hi=coordinate_box(prep,cells);bound=combined_bounds(x,t,rad,1.,b.lower,b.upper,b.facet_width,lo,hi,av);ctx=make_current_exclusions(bound,prep,x,t,rad,1.,(d,c),k,av,'source','target')
    args=(prep,x,t,rad,1.,cells,k,av,(d,c),ctx,'source','target')
    r,s=prove_current_exclusion(*args,retain_geometry=True);self.assertFalse(r.certified);self.assertIsNotNone(s);pts,_,_,_=minimum_points(prep,k)
    alt=prove_reused_fallback(*args,s,pts);self.assertTrue(alt.certified)
    other=tuple(TriangleEnvelope(z.depths,z.codes,engine=z.engine)for z in cells)
    with self.assertRaises(ValueError):prove_reused_fallback(prep,x,t,rad,1.,other,k,av,(d,c),ctx,'source','target',s,pts)
    object.__setattr__(s,'digest','x')
    with self.assertRaises(ValueError):prove_reused_fallback(*args,s,pts)
    r,s=prove_current_exclusion(*args,retain_geometry=True)
    old=cells[0].vertices;bad=old.copy();bad[0,0,0]+=1e-8;bad=np.frombuffer(bad.tobytes(),dtype=np.float64).reshape(bad.shape);object.__setattr__(cells[0],'vertices',bad)
    with self.assertRaises(ValueError):prove_reused_fallback(*args,s,pts)
 def test_runner_exact_full_proof_and_failure(self):
    rng=np.random.default_rng(3503);n=4;x=np.zeros(D);x[0]=1.;m=np.zeros(D);s=np.ones(D)
    for scenario in ('interior','corner','robust','mixed','full'):
      p=rng.dirichlet(np.ones(3),size=(n,FACES));t=np.zeros(D*D+D)
      if scenario=='interior':p[:,0]=np.nan;t[-D:-D+2]=1.
      elif scenario=='corner':p[:,0]=np.nan;t[0]=1.
      elif scenario=='robust':p[:,0]=np.nan;p[0,1]=[1.,0.,0.];p[1:,1]=[0.,1.,0.];t[2]=8.;t[-D:-D+2]=.01
      elif scenario=='mixed':p[0,0]=np.nan;t[-D:-D+2]=1.
      else:t[-D:-D+2]=1.
      pl=encode(t,'column');kw=dict(source_view='source',target_view='target',budget_bits=n*FACES*2*4,policy='joint',coarse_depth=3,witness_policy='periodic4')
      a=run_joint_source_model(x,m,s,pl,TriangleProducer(p),**kw,witness_engine='gated_interior')
      b=run_joint_source_model(x,m,s,pl,TriangleProducer(p),**kw,witness_engine='gated_interior_reuse')
      for key in ('status','winner','possible','shared_gap_lower','actions','transport_bytes','depths','codes','irreducible_missing_witness','witness_pairs','witness_best_vertices','witness_worst_vertices','witness_best_points','witness_current_pairs','witness_interior_locations','witness_checks','witness_partial_max','witness_pair_evaluations','witness_negative_gates','witness_positive_gates','witness_fallback_gates','witness_interior_attempts','witness_interior_checks','witness_interior_proofs','witness_interior_improved_facets'):
          self.assertEqual(getattr(a,key),getattr(b,key),key)
      self.assertEqual(a.witness_center_evaluations-b.witness_center_evaluations,b.witness_reused_center_rows)
      self.assertGreaterEqual(a.witness_hypothetical_packet_bytes,b.witness_hypothetical_packet_bytes)
      if scenario=='interior':self.assertTrue(b.irreducible_missing_witness);self.assertGreater(b.witness_reused_center_rows,0)
      if scenario in ('corner','full'):self.assertEqual(b.witness_reuse_retained_bytes,0)

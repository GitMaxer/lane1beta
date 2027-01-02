import unittest
import numpy as np
from .reviewed_witness_vertices import reviewed_synthetic,reviewed_fast_bounds,reviewed_coordinate_box
from .joint_source_model import run_joint_source_model,TriangleProducer,D,FACES,center_model,coordinate_box
from ..goa_orange_geometry.progressive_model_precision import encode
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope
from ..goa_orange_integration.triangular_facet_wire import encode_triangle_wire
from ..goa_orange_integration.directed_score_bounds import PreparedDirectedScore
from ..goa_orange_integration.fast_directed_score_bounds import fast_bounds

class ReviewedVerticesTests(unittest.TestCase):
 def test_dyadic_geometry_and_eval_bitwise(self):
    rng=np.random.default_rng(3201);checks=0
    for n in (2,7,32,128):
      for mode in ('random','corners','deep','zero'):
        k=rng.random((n,FACES))>.3;d=rng.integers(0,17,(n,FACES));d=np.where(k,d,0)
        if mode=='deep':d=np.where(k,16,0)
        if mode=='zero':d[:]=0
        c=np.array([[int(rng.integers(0,1<<(2*int(z))))for z in row]for row in d],np.int64)
        if mode=='corners':c=np.array([[int(rng.integers(0,3))*((1<<(2*int(z)))-1)//3 for z in row]for row in d],np.int64)
        cells=tuple(TriangleEnvelope(tuple(map(int,x)),tuple(map(int,y)),engine='scalar'if i%2 else'vectorized')for i,(x,y)in enumerate(zip(d,c,strict=True)))
        best=tuple(map(int,rng.integers(0,3,FACES)));worst=tuple(map(int,rng.integers(0,3,FACES)))
        batch=reviewed_synthetic(cells,k,best,worst,d,c)
        aug=tuple(TriangleEnvelope(x,y,engine='vectorized')for x,y in zip(batch.depths,batch.codes,strict=True))
        self.assertEqual(batch.vertices.tobytes(),np.stack([z.vertices for z in aug]).tobytes())
        self.assertEqual(batch.packets,tuple(map(encode_triangle_wire,aug)))
        theta=np.r_[rng.normal(size=D*D),rng.random(D)];x=rng.normal(size=D);m=rng.normal(size=D);s=rng.uniform(.1,2,D)
        prep=PreparedDirectedScore(center_model(theta,'source','target'),x,m,s)
        a=fast_bounds(prep,aug);b=reviewed_fast_bounds(prep,batch)
        self.assertEqual(a,b)
        for aa,bb in zip(coordinate_box(prep,aug),reviewed_coordinate_box(prep,batch),strict=True):self.assertEqual(aa.tobytes(),bb.tobytes())
        checks+=n*2*FACES*9
    self.assertEqual(checks,4*sum((2,7,32,128))*2*FACES*9)
 def test_tamper_current_and_synthetic_refused(self):
    n=2;d=np.full((n,FACES),3);d[:,0]=0;c=np.zeros_like(d);k=d>0;best=(0,)*FACES;worst=(1,)*FACES
    def cells():return tuple(TriangleEnvelope(tuple(map(int,x)),tuple(map(int,y)))for x,y in zip(d,c))
    a=cells();wrong=d.copy();wrong[0,1]=4
    with self.assertRaises(ValueError):reviewed_synthetic(a,k,best,worst,wrong,c)
    b=a[0].vertices.copy();object.__setattr__(a[0],'vertices',b)
    with self.assertRaises(ValueError):reviewed_synthetic(a,k,best,worst,d,c)
    a=cells();b=a[0].vertices.copy();b[1,0,0]+=1e-8;b=np.frombuffer(b.tobytes(),dtype=np.float64).reshape(b.shape);object.__setattr__(a[0],'vertices',b)
    with self.assertRaises(ValueError):reviewed_synthetic(a,k,best,worst,d,c)
    a=cells();object.__setattr__(a[0],'logical_bits',0)
    with self.assertRaises(ValueError):reviewed_synthetic(a,k,best,worst,d,c)
    a=cells();object.__setattr__(a[0],'codes',(0,)*5+(1<<20,))
    with self.assertRaises(ValueError):reviewed_synthetic(a,k,best,worst,d,c)
    a=cells();badk=k.copy();badk[0,1]=False
    with self.assertRaises(ValueError):reviewed_synthetic(a,badk,best,worst,d,c)
    batch=reviewed_synthetic(cells(),k,best,worst,d,c);object.__setattr__(batch,'packets',batch.packets[:-1]+(b'bad',))
    prep=PreparedDirectedScore(center_model(np.zeros(D*D+D),'source','target'),np.zeros(D),np.zeros(D),np.ones(D))
    with self.assertRaises(ValueError):reviewed_fast_bounds(prep,batch)
 def test_runner_full_proof_pair_and_gate_parity(self):
    rng=np.random.default_rng(3203);n=4;x=np.zeros(D);x[0]=1.;m=np.zeros(D);s=np.ones(D);theta=np.zeros(D*D+D);theta[0]=1.;planes=encode(theta,'column');p=rng.dirichlet(np.ones(3),size=(n,6))
    for mask in ('full','one','all','unavailable'):
      q=p.copy();av=np.ones(n,bool)
      if mask=='one':q[0,0]=np.nan
      elif mask=='all':q[:,0]=np.nan
      elif mask=='unavailable':av[0]=False
      for policy in ('initial','periodic4'):
        kw=dict(source_view='source',target_view='target',budget_bits=n*6*2*4,policy='joint',coarse_depth=3,witness_policy=policy)
        a=run_joint_source_model(x,m,s,planes,TriangleProducer(q,av),**kw,witness_engine='gated')
        b=run_joint_source_model(x,m,s,planes,TriangleProducer(q,av),**kw,witness_engine='gated_reuse')
        for key in ('status','winner','possible','shared_gap_lower','actions','transport_bytes','depths','codes','irreducible_missing_witness','witness_pairs','witness_best_vertices','witness_worst_vertices','witness_checks','witness_partial_max','witness_center_evaluations','witness_pair_evaluations','witness_hypothetical_packet_bytes','witness_local_numeric_bytes','witness_negative_gates','witness_positive_gates','witness_fallback_gates'):
          self.assertEqual(getattr(a,key),getattr(b,key),key)
        if mask in ('full','unavailable'):self.assertEqual(b.witness_geometry_review_bytes,0)
        else:self.assertGreater(b.witness_geometry_review_bytes,0)

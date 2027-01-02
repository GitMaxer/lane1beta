import unittest
import numpy as np
from .joint_source_model import TriangleProducer,run_joint_source_model,replay_hybrid_cells,replay_model_wire
from .test_joint_source_model import truth_score,audit
from ..goa_orange_geometry.progressive_model_precision import encode,D
from ..goa_orange_integration.triangular_facet_geometry import triangular_envelope
from ..goa_orange_integration.triangular_facet_wire import encode_triangle_wire

class HybridSourcePrefixTests(unittest.TestCase):
 def test_actual_prefix_round_replay_and_accounting(self):
    rng=np.random.default_rng(2801);n=8;p=rng.dirichlet(np.ones(3),size=(n,6));x=rng.normal(size=D);m=np.zeros(D);s=np.ones(D);t=np.r_[rng.normal(size=D*D),rng.random(D)];planes=encode(t,'column')
    truth=truth_score(t,x,p,m,s)
    for policy in ('joint','fixed16'):
     for depth in (1,2,3):
      r=run_joint_source_model(x,m,s,planes,TriangleProducer(p),source_view='source',target_view='target',budget_bits=n*6*2*4,policy=policy,coarse_depth=depth,round_width=16)
      audit(self,r,truth);self.assertEqual(r.initial_cell_bits,2*depth*n*6);self.assertLessEqual(r.cell_bits,n*6*2*4)
      self.assertEqual(r.initial_cell_wire_bytes,sum(map(len,r.initial_cell_packets)));self.assertGreater(r.initial_cell_wire_bytes,0)
      self.assertEqual(r.transport_bytes,r.initial_cell_wire_bytes+len(r.cell_round_wire)+len(r.model_wire)+r.unique_model_read_bytes)
      self.assertEqual(r.transport_plus_final_archive_bytes,r.transport_bytes+(r.cell_final_wire_bytes if r.cell_round_wire else 0))
      a,b,nrounds=replay_hybrid_cells(r.initial_cell_packets,r.cell_round_wire,n)
      self.assertEqual(tuple(tuple(map(int,v))for v in a),r.depths);self.assertEqual(tuple(tuple(map(int,v))for v in b),r.codes);self.assertEqual(nrounds,r.cell_rounds)
      mt=replay_model_wire(r.model_wire,8 if policy=='joint'else 16);self.assertEqual(tuple(map(int,mt)),r.tiers)
    bulk=run_joint_source_model(x,m,s,planes,TriangleProducer(p),source_view='source',target_view='target',budget_bits=n*6*2*4,policy='bulk16',bulk_depth=4)
    self.assertEqual(bulk.transport_bytes,bulk.unique_model_read_bytes+bulk.cell_final_wire_bytes);self.assertEqual(bulk.transport_plus_final_archive_bytes,bulk.transport_bytes)
    with self.assertRaises(ValueError):run_joint_source_model(x,m,s,planes,TriangleProducer(p),source_view='source',target_view='target',budget_bits=n*6*2,policy='joint',coarse_depth=2)
    with self.assertRaises(ValueError):replay_hybrid_cells(bulk.initial_cell_packets[:-1],b'',n)
    with self.assertRaises(ValueError):replay_hybrid_cells(bulk.initial_cell_packets,b'\x00\x02\x00\x00',n)

 def test_missing_and_same_prefix_nonanticipation(self):
    rng=np.random.default_rng(2809);n=6;p=rng.dirichlet(np.ones(3),size=(n,6));x=rng.normal(size=D);m=np.zeros(D);s=np.ones(D);t=np.r_[rng.normal(size=D*D),rng.random(D)];planes=encode(t,'column');truth=truth_score(t,x,p,m,s)
    missing=p.copy();missing[np.arange(n),np.arange(n)%6]=np.nan
    r=run_joint_source_model(x,m,s,planes,TriangleProducer(missing),source_view='source',target_view='target',budget_bits=n*6*2*4,policy='joint',coarse_depth=2)
    audit(self,r,truth);self.assertEqual(r.initial_cell_bits,2*2*n*5);self.assertTrue(all(r.depths[i][i%6]==0 for i in range(n)))
    avail=np.ones(n,bool);avail[-1]=False
    r=run_joint_source_model(x,m,s,planes,TriangleProducer(p,avail),source_view='source',target_view='target',budget_bits=n*6*2*4,policy='joint',coarse_depth=2)
    self.assertEqual(r.status,'unavailable_candidate');self.assertIsNone(r.winner);self.assertFalse(r.initial_cell_packets);self.assertIn(n-1,r.possible)
    # Construct another actual point strictly inside each same prefix
    # cell; policies must agree until the first distinct revealed child.
    q=[]
    for row in p:
      cell=triangular_envelope(row,np.full(6,2),engine='vectorized');vertices=cell.vertices
      q.append(np.einsum('fv,fvc->fc',rng.dirichlet(np.ones(3),size=6),vertices))
    q=np.asarray(q)
    pa=TriangleProducer(p);pb=TriangleProducer(q)
    self.assertEqual(pa.bulk(2),pb.bulk(2))
    a=run_joint_source_model(x,m,s,planes,pa,source_view='source',target_view='target',budget_bits=n*6*2*4,policy='joint',coarse_depth=2,round_width=8)
    z=run_joint_source_model(x,m,s,planes,pb,source_view='source',target_view='target',budget_bits=n*6*2*4,policy='joint',coarse_depth=2,round_width=8)
    self.assertEqual(a.initial_cell_packets,z.initial_cell_packets)
    offa=offz=0
    for aa,zz in zip(a.actions,z.actions):
      self.assertEqual(aa,zz)
      if aa[0]=='model':continue
      nb=2+2*len(aa[1]);wa=a.cell_round_wire[offa:offa+nb];wz=z.cell_round_wire[offz:offz+nb];offa+=nb;offz+=nb
      if wa!=wz:break

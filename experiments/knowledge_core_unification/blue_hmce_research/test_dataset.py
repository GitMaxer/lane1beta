"""Independent tests use only the span-shaped API, not a candidate model."""
from dataclasses import dataclass
from types import SimpleNamespace
import unittest
import numpy as np
import dataset

@dataclass(frozen=True)
class Span: start:int; end:int
@dataclass(frozen=True)
class AField: axis:str; span:Span; low:float; high:float; unit:str='1'; kind:str='number'
@dataclass(frozen=True)
class BField: axis:str; label:str; present:bool; span:Span
@dataclass(frozen=True)
class Observation:
    source_id:str; revision:int; raw:bytes; identity:Span
    a:tuple=(); b:tuple=(); role:Span|None=None; context:tuple=(); path:tuple=()
API=SimpleNamespace(Span=Span,AField=AField,BField=BField,Observation=Observation)

class DatasetTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.rows=dataset.build(dataset.SEEDS[0],'sparse_mix',API)
 def test_counts_splits(self):
  receipt=dataset.dataset_receipt(self.rows)
  self.assertEqual(receipt['counts'],{'held_combo':256,'fit':768,'cal':384,'held_seen':384,'held_unknown':128,'fit_trajectory':128,'held_trajectory':128,'held_role_pair':64,'held_context_pair':64,'held_paraphrase_pair':64})
  fit={(r.gold.identity,r.gold.role,r.gold.context)for r in self.rows if r.gold.split in ('fit','cal')};held={(r.gold.identity,r.gold.role,r.gold.context)for r in self.rows if r.gold.split=='held_combo'}
  self.assertFalse(fit&held);self.assertEqual(len(fit),384);self.assertEqual(len(held),128)
  self.assertEqual(len({r.gold.source_id for r in self.rows}),len(self.rows))
 def test_exact_utf8_spans(self):
  for r in self.rows:
   o=r.observation;raw=o.raw;g=r.gold
   def token(span):return raw[span.start:span.end].decode('utf-8','strict')
   self.assertTrue(token(o.identity).startswith('ent_'));self.assertEqual(token(o.role),f'role{g.role}');self.assertEqual(token(o.context[0]),f'ctx{g.context}')
   self.assertEqual(tuple(token(s)for s in o.path),tuple(f'evt{x:02d}'for x in g.path))
   self.assertLessEqual(max(abs(float(token(f.span))-a)for f,a in zip(o.a,g.a_measured)),1e-8)
   observed={f.label:int(f.present)for f in o.b};want={f'b{k:02d}':x for k,x in enumerate(g.b_state)if x>=0};self.assertEqual(observed,want)
   for f in o.b:self.assertEqual(token(f.span),f.label if f.present else '!'+f.label)
 def test_exact_order_only_pairs(self):
  groups={}
  for r in self.rows:
   if r.gold.pair_id and r.gold.kind=='trajectory':groups.setdefault(r.gold.pair_id,[]).append(r)
  self.assertEqual(len(groups),128)
  for a,b in groups.values():
   self.assertTrue(np.array_equal(a.base_query,b.base_query));self.assertEqual(a.gold.path,b.gold.path[::-1]);self.assertEqual(a.gold.a_measured,b.gold.a_measured);self.assertEqual(a.gold.b_state,b.gold.b_state);self.assertNotEqual(a.observation.raw,b.observation.raw)
  train={tuple(sorted(r.gold.path))for r in self.rows if r.gold.split=='fit_trajectory'};held={tuple(sorted(r.gold.path))for r in self.rows if r.gold.split=='held_trajectory'};self.assertFalse(train&held)
 def test_no_gold_in_inputs(self):
  for r in self.rows:
   self.assertNotIn('target',r.observation.__dict__);self.assertNotIn('relation_label',r.observation.__dict__);self.assertNotIn(str(r.gold.relation_label).encode()+b' target',r.observation.raw)
   self.assertEqual(r.base_query.shape,(64,));self.assertAlmostEqual(float(np.linalg.norm(r.base_query)),1.,places=6)
 def test_determinism_and_fresh_seed(self):
  a=dataset.dataset_receipt(self.rows);b=dataset.dataset_receipt(dataset.build(dataset.SEEDS[0],'sparse_mix',API));c=dataset.dataset_receipt(dataset.build(dataset.SEEDS[1],'sparse_mix',API));self.assertEqual(a,b);self.assertNotEqual(a['sha256'],c['sha256'])
 def test_near_twins_share_semantics(self):
  w=dataset.World(dataset.SEEDS[0],'sparse_mix',API)
  for i,j in w.twins.items():
   self.assertGreater(float(w.texture[i]@w.texture[j]),.99);self.assertNotEqual(w.identity_names[i],w.identity_names[j]);a,b=w.true_values(i,1,3);c,d=w.true_values(j,1,3);self.assertTrue(np.array_equal(a,c));self.assertTrue(np.array_equal(b,d))

if __name__=='__main__':unittest.main(verbosity=2)

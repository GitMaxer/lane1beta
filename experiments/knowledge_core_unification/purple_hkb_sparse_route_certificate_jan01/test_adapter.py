import unittest
import numpy as np
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.superposition import _directory,values
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from dataclasses import replace
from experiments.knowledge_core_unification.hkb.bound_world import HOME,record
from experiments.knowledge_core_unification.hkb.content_scalar import SearchGeometry
from experiments.knowledge_core_unification.hkb.lattice import Field
from fixture import fixture,route,cue_for,SOUTH
from adapter import Session,Route
class TestAdapter(unittest.TestCase):
 def setUp(self):
  self.w,self.m,self.s=fixture(4301,12)
  self.a=Session(self.s,self.w.body)
  self.cue=cue_for(self.w,"held-0")
 def test_parity(self):
  routes=(route(HOME,self.cue),route(SOUTH,self.cue))
  a=self.a.query(routes); b=self.a.query(routes,reference_geometry=SearchGeometry(self.s))
  self.assertEqual(a.route_outputs,b.route_outputs);self.assertEqual(a.source_proofs,b.source_proofs)
  self.assertEqual(a.status,"ambiguous");self.assertIsNone(a.selected);self.assertFalse(a.source_authority)
  self.assertIn(b"hkb.route_certificate.v1",a.wire());self.assertIn(b'"execution_permitted":false',a.wire());self.assertTrue(self.a.verify_current(a,routes));self.assertFalse(self.a.verify_current(replace(a,status="candidate_only"),routes))
 def test_foreign(self):
  other,_,_=fixture(4301,12)
  self.assertEqual(Session(self.s,other.body).query((route(HOME,self.cue),)).status,"foreign")
 def test_revision_and_revoke(self):
  rs=(route(HOME,self.cue),); before=self.a.query(rs)
  self.assertEqual(before.status,"candidate_only")
  pins=record(self.w.body,"dup","duplicate",self.w.states["held-0"])
  self.assertEqual(self.a.query(rs).status,"stale")
  self.assertFalse(self.a.verify_current(before,rs))
  m=self.m.refresh(); a=Session(self.s.reseal(m),self.w.body);r=a.query(rs,top_k=1)
  self.assertEqual(r.status,"ambiguous");self.assertIsNone(r.selected)
  self.w.body.revoke(pins[0]);ma=m.refresh();new=Session(a.seal.reseal(ma),self.w.body)
  self.assertEqual(new.query(rs).status,"candidate_only")
  corrected=record(self.w.body,"obs-held-0","held-0",self.w.states["held-1"],revision=1)
  self.assertEqual(new.query(rs).status,"stale")
  nb=Session(new.seal.reseal(ma.refresh()),self.w.body)
  self.assertNotEqual(nb.query(rs).selected,before.selected)
 def test_coherent_payload_tamper(self):
  key=(*HOME,"sense","agent","held-0","patient")
  current=next(p for p in self.m.pages if any(s.key==key for s in p.slots))
  fields=current.unbind(self.m.seed)
  old=fields[key]
  altered=Field(tuple((i,63-l,(0.,0.,1.)) for i,l,w in old.rows))
  fields[key]=altered
  changed=replace(current,signal=(current.design(self.m.seed)@np.concatenate([values(fields[s.key]) for s in current.slots])).astype("<f8").tobytes())
  pages=tuple(changed if p is current else p for p in self.m.pages)
  hash=sha256(_directory(self.m.owner,self.m.predicates,self.m.width,self.m.seed,pages))
  for p in pages:hash.update(p.signal)
  tampered=replace(self.m,pages=pages,generation=hash.hexdigest())
  a=Session(SealedMemory(tampered),self.w.body)
  self.assertEqual(a.query((route(HOME,altered),),top_k=1).status,"interference")
 def test_unknown_budget(self):
  self.assertEqual(self.a.query((route(("alien","nowhere",1),self.cue),)).status,"unknown")
  self.assertEqual(self.a.query((route(HOME,Field(())),route(SOUTH,self.cue))).status,"unqualified")
  self.assertEqual(self.a.query((route(HOME,self.cue),route(SOUTH,self.cue)),max_pages=1).status,"budget")
 def test_direction(self):
  cue=cue_for(self.w,"rev-held-0",SOUTH,True)
  self.assertTrue(cue.rows)
  ry=self.a.query((route(SOUTH,cue,True),))
  self.assertEqual(ry.status,"candidate_only");self.assertEqual(ry.selected[1][5],"rev-held-0")
  # reverse in HOME has no before field; no inference from opposite role
  result=self.a.query((route(HOME,self.cue,True),route(SOUTH,self.cue)))
  self.assertEqual(result.route_outputs[0].status,"unknown")
  self.assertEqual(result.route_outputs[1].status,"candidate_only")
if __name__=="__main__":unittest.main()

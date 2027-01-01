import unittest
from dataclasses import replace
from fixture import fixture,HOME,SOUTH,ROLES
from paths import Session,Chain,Step

class TestPaths(unittest.TestCase):
 def setUp(self):
  self.b,self.write,self.pins,self.steps,self.chains,self.truth=fixture(7403,12)
  self.s=Session(self.b)
 def test_held_composition(self):
  a=self.s.query(self.chains)
  self.assertEqual(a.status,"complete")
  self.assertEqual([x.selected for x in a.outcomes],[self.truth[r.start] for r in self.chains])
  self.assertFalse(a.source_authority);self.assertFalse(a.execution_permitted)
  self.assertTrue(self.s.verify_current(a,self.chains))
  self.assertEqual(a.semantic(),self.s.query(self.chains,strategy="uncached").semantic())
  self.assertEqual(a.semantic(),self.s.query(self.chains,strategy="flat").semantic())
  self.assertEqual(a.semantic(),self.s.query(self.chains,strategy="source_index").semantic())
  self.assertLess(a.probes_computed,a.probes_used)
  self.assertIn(b"hkb.proof_dag.v1",a.wire())
 def test_alternatives(self):
  paths=(Chain("fork",self.steps),Chain("fork2",self.steps))
  r=self.s.query(paths)
  self.assertEqual([x.status for x in r.outcomes],["ambiguous","ambiguous"])
  self.assertEqual(len(r.outcomes[0].complete),2)
  self.assertEqual(len(r.outcomes[1].complete),1)
  self.assertTrue(all(x.selected is None for x in r.outcomes))
  self.assertEqual(r.semantic(),self.s.query(paths,strategy="flat").semantic())
 def test_refusals(self):
  paths=tuple(Chain(k,self.steps) for k in ("weak","bad","contradiction","new","alien"))
  r=self.s.query(paths)
  self.assertEqual(r.outcomes[0].status,"insufficient_evidence")
  self.assertEqual(r.outcomes[1].status,"explicit_absence")
  self.assertEqual(r.outcomes[2].status,"conflict")
  self.assertEqual(r.outcomes[3].status,"unknown")
  self.assertEqual(r.outcomes[4].status,"ungrounded")
  self.assertEqual(r.semantic(),self.s.query(paths,strategy="flat").semantic())
 def test_context_time(self):
  a=Chain("root-0",(self.steps[0],Step(SOUTH,"b",*ROLES)))
  b=Chain("root-0",(replace(self.steps[0],location=("lab","north",8)),self.steps[1]))
  self.assertEqual([x.status for x in self.s.query((a,b)).outcomes],["different_episode","unordered"])
 def test_revision_and_revoke(self):
  old=self.s.query(self.chains);self.assertTrue(self.s.verify_current(old,self.chains))
  self.b.revoke(self.pins["b-mid-0"][0]);self.assertEqual(self.s.query(self.chains).status,"stale")
  self.assertFalse(self.s.verify_current(old,self.chains))
  new=Session(self.b).query(self.chains)
  for chain,r in zip(self.chains,new.outcomes):
   self.assertEqual(r.status,"insufficient_evidence" if int(chain.start.split("-")[1])%4==0 else "composed_candidate")
 def test_actual_cross_context_conflict_and_revision(self):
  old=self.s.query(self.chains)
  self.write("b-mid-0","mid-0","b","last-2",place=SOUTH,groups=("blue",),revision=1)
  self.assertEqual(self.s.query(self.chains).status,"stale")
  nxt=Session(self.b)
  r=nxt.query(self.chains)
  self.assertEqual(r.semantic(),nxt.query(self.chains,strategy="flat").semantic())
  affected=[x for c,x in zip(self.chains,r.outcomes) if int(c.start.split("-")[1])%4==0]
  self.assertTrue(all(x.status=="conflict" for x in affected))
  self.write("b-mid-0","mid-0","b","last-2",groups=("red",),revision=1)
  self.write("b-mid-0","mid-0","b","last-2",groups=("blue",),revision=2)
  self.assertEqual(nxt.query(self.chains).status,"stale")
  final=Session(self.b).query(self.chains)
  for chain,x in zip(self.chains,final.outcomes):
   self.assertEqual(x.status,"composed_candidate")
   if int(chain.start.split("-")[1])%4==0:self.assertEqual(x.selected,"end-1")
   else:self.assertEqual(x.selected,self.truth[chain.start])
 def test_convergent_alternatives_and_role_direction(self):
  self.write("new-1","new","a","mid-0")
  self.write("new-2","new","a","mid-0")
  nxt=Session(self.b)
  # Two distinct observed occurrences that converge on same endpoint remain separate paths.
  r=nxt.query((Chain("new",self.steps),))
  self.assertEqual(r.outcomes[0].status,"ambiguous")
  self.assertEqual(len(r.outcomes[0].complete),2)
  self.assertEqual(len({x.endpoints[-1] for x in r.outcomes[0].complete}),1)
  self.assertEqual(len({x.edges[0] for x in r.outcomes[0].complete}),2)
  self.assertIsNone(r.outcomes[0].selected)
  # Inverse direction is grounded in actual source row; fan-in to original
  # roots remains ambiguous rather than choosing an arbitrary nearest identity.
  reverse=tuple(Step(HOME,op,"patient","agent") for op in ("c","b","a"))
  inv=nxt.query((Chain("end-0",reverse),),strategy="source_index")
  self.assertEqual(inv.outcomes[0].status,"ambiguous")
  self.assertGreaterEqual(len(inv.outcomes[0].complete),3)
  self.assertEqual(inv.semantic(),nxt.query((Chain("end-0",reverse),),strategy="flat").semantic())
 def test_foreign_budget(self):
  other,*_=fixture(7403,12)
  self.assertEqual(Session(self.b,other).query(self.chains).status,"foreign")
  r=self.s.query(self.chains,max_probes=1);self.assertEqual(r.status,"budget");self.assertFalse(r.outcomes or r.edges)
if __name__=="__main__":unittest.main()

import unittest
from relation_learning import SparseIdentitySpace,Grounding,Transition,RoleObservation,LearnedRelations,LearnedRoleBinder,induce_map
from run_experiment import make,run,oracle_chain,CUES,TRAIN_COORDS

class Relations(unittest.TestCase):
 def setUp(self):
  self.S,self.G,self.M,self.O,self.C,self.R,self.seen=make(101)
  self.rel=LearnedRelations(self.S,self.G,self.O,self.C)
  self.role=LearnedRoleBinder(self.S,self.G,self.R)
 def command(self,id,*cues):return ('please',*self.M[id],*tuple(t for c in cues for t in c),'now')
 def test_sparse_identity_unique_and_bounded(self):
  self.assertEqual(len({self.S.sparse(i)for i in self.S.by_id}),16)
  self.assertTrue(all(len(self.S.sparse(i))==2 for i in self.S.by_id))
  with self.assertRaises(ValueError):SparseIdentitySpace([('a',(0,0)),('b',(0,0))],(4,4))
 def test_learned_maps_same_observed_then_unseen(self):
  for r in self.O:self.assertEqual(self.rel.infer(self.command(r.start,r.cue)).identity,r.end)
  for x in self.S.by_coord:
   if x in TRAIN_COORDS:continue
   uid=self.S.by_coord[x]
   for cue in CUES:
    self.assertEqual(self.rel.infer(self.command(uid,cue)).identity,oracle_chain(self.S,uid,(cue,)))
    self.assertIsNone(self.rel.infer(self.command(uid,cue),mode='exact').identity)
 def test_inverse_and_order(self):
  for uid in self.S.by_id:
   self.assertEqual(self.rel.infer(self.command(uid,CUES[0],CUES[2])).identity,uid)
   a=self.rel.infer(self.command(uid,CUES[0],CUES[1]));b=self.rel.infer(self.command(uid,CUES[1],CUES[0]))
   self.assertNotEqual(a.identity,b.identity);self.assertEqual(a.identity,oracle_chain(self.S,uid,(CUES[0],CUES[1])))
   self.assertEqual(self.rel.infer(self.command(uid,CUES[0],CUES[1]),mode='bag').identity,self.rel.infer(self.command(uid,CUES[1],CUES[0]),mode='bag').identity)
 def test_ambiguity_and_incomplete_relation_abstain(self):
  diagonal=[Transition(('diag',),self.S.by_coord[(x,x)],self.S.by_coord[(x,x)])for x in range(4)]
  m,reason=induce_map(self.S,diagonal);self.assertIsNone(m);self.assertEqual(reason,'incomplete_or_ambiguous_coordinate_binding')
  m,_=induce_map(self.S,self.O[:2]);self.assertIsNone(m)
 def test_conflicting_observation_rejected(self):
  r=self.O[0];other=next(x for x in self.S.by_id if x!=r.end)
  with self.assertRaises(ValueError):LearnedRelations(self.S,self.G,[*self.O,Transition(r.cue,r.start,other)],self.C)
 def test_homonyms_grounded_or_abstain(self):
  ids=[g.identity for g in self.G if g.alias=='echo'];self.assertEqual(len(ids),2)
  for uid in ids:self.assertEqual(self.rel.infer(self.command(uid,CUES[0])).identity,oracle_chain(self.S,uid,(CUES[0],)))
  for raw in (('please','echo','dax','now'),('please','amber','echo','violet','dax','now')):self.assertIsNone(self.rel.infer(raw).identity)
 def test_unknown_and_incomplete_cues(self):
  uid=next(iter(self.S.by_id))
  for q in (('unknown',),('turn',),('dax','unknown')):self.assertIsNone(self.rel.infer(self.command(uid,q)).identity)
 def test_overlapping_learned_raw_cues(self):
  first=[r for r in self.O if r.cue==CUES[0]];extra=[Transition(('dax','turn'),r.start,r.end)for r in first]
  m=LearnedRelations(self.S,self.G,[*self.O,*extra],self.C);uid=next(iter(self.S.by_id))
  self.assertEqual(m.infer(self.command(uid,('dax','turn','az'))).status,'ambiguous_overlapping_cues')
 def test_unregistered_composed_identity_abstain(self):
  # Learn unique shift from complete slot-value coverage despite one missing
  # identity address. Composing into that missing coordinate must abstain.
  pairs=[(f'e{x}{y}',(x,y))for x in range(3)for y in range(3)if (x,y)!=(2,2)]
  S=SparseIdentitySpace(pairs,(3,3));ground=[Grounding(i,i,('known',))for i,_ in pairs]
  obs=[Transition(('move',),i,S.by_coord[((x+1)%3,y)])for i,(x,y)in pairs if ((x+1)%3,y) in S.by_coord]
  m=LearnedRelations(S,ground,obs,[('please','e00','move')]);self.assertIsNotNone(m.models[('move',)])
  res=m.infer(('please','e12','move'));self.assertEqual(res.status,'unregistered_composed_identity');self.assertIsNone(res.identity)
 def test_role_virtual_coordinates_and_withheld_template(self):
  a,b=next((x,y)for x in sorted(self.S.by_id)for y in sorted(self.S.by_id)if x!=y and (x,y)not in self.seen and (y,x)not in self.seen and self.M[x][0]!='echo'and self.M[y][0]!='echo')
  scene=('now','destination',*self.M[b],'then','from',*self.M[a]);q=('identify','origin');res=self.role.infer(scene,q)
  self.assertEqual(res.identity,a);self.assertEqual(res.inferred_query_slot,0);self.assertEqual(len(res.virtual_role_addresses),4)
  self.assertEqual(tuple(x for x in res.virtual_role_addresses if x<8),self.S.sparse(a));self.assertEqual(tuple(x-8 for x in res.virtual_role_addresses if x>=8),self.S.sparse(b))
  self.assertEqual(self.role.infer(scene,('identify','destination')).identity,b)
  self.assertIsNone(self.role.infer(scene,q,mode='exact').identity)
 def test_ambiguous_question_role_abstain(self):
  o=self.R[0];self.assertEqual(self.role.infer(o.scene,('which','origin','destination')).status,'ambiguous_query_role')
 def test_observed_labels_not_inferred_from_case_name(self):
  o=self.R[0];wrong=RoleObservation(o.scene,o.question,o.observed_start,o.observed_end,'unknown')
  with self.assertRaises(ValueError):LearnedRoleBinder(self.S,self.G,[wrong])
 def test_actual_entrypoint_dataset(self):
  r=run(101);t=r['controls'];self.assertEqual(t['noncommutative_chain']['ordered']['correct'],32);self.assertEqual(t['noncommutative_chain']['bag']['correct'],16);self.assertEqual(t['role_paraphrase']['learned']['correct'],t['role_paraphrase']['learned']['total'])
if __name__=='__main__':unittest.main()

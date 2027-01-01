import unittest
from types import MappingProxyType
from experiments.knowledge_core_unification.hkb.contract import encode
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke
from fixture27 import *
from adapter27 import *
from search27 import *
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.theta=train()
 def setUp(self):
  self.w=build(78201);self.a=Adapter(self.w,self.theta);self.q={q['kind']:q for q in panel(self.w)}
 def frame(self,k):p=prepare(self.a,self.q[k]);return adjudicate(p,self.q[k],stripe(p))
 def test_actual_hidden_complement_and_acquisition(self):
  p=prepare(self.a,self.q['missing_mix']);full=stripe(p);flat=Flat(self.a);self.assertEqual(full,flat.full_query(p));f=admit(self.a,self.q['missing_mix'],full);self.assertEqual(f['status'],'unobserved_product');self.assertEqual(f['winning_product'],self.w['missing'])
  active=adjudicate(p,self.q['missing_mix'],flat.active_query(p));self.assertEqual(active['status'],'candidate_only');self.assertNotEqual(active['candidate'],self.w['missing'])
  with self.assertRaises(ValueError):admit(self.a,self.q['missing_mix'],flat.active_query(p))
  with self.assertRaises(ValueError):verify(self.a,self.q['missing_mix'],active)
  name,ops=next(mutations(self.w));r=self.a.update(ops);self.assertEqual(r['affected_anchors'],0);self.assertEqual(r['affected_routes'],1);self.assertEqual(self.frame('missing_mix')['candidate'],self.w['missing']);self.assertEqual(self.a.theta_sha,sha(self.theta))
 def test_actual_new_factor_descriptor_and_frozen_theta(self):
  it=mutations(self.w);self.assertNotEqual(self.frame('new_identity')['status'],'candidate_only')
  for phase,ops in it:
   r=self.a.update(ops)
   if phase in ('new_identity','new_role','new_context'):
    self.assertEqual(r['affected_anchors'],1);self.assertEqual(r['affected_routes'],1);self.assertEqual(self.frame(phase)['candidate'],self.w['future'][phase.split('_')[1]])
   self.assertEqual(self.a.theta_sha,sha(self.theta))
   if phase=='new_context':break
 def test_local_weak_conflict_and_distant_preservation(self):
  distant=self.a.routes[self.w['distant']].wire()
  for phase,ops in mutations(self.w):
   self.a.update(ops);self.assertEqual(self.a.routes[self.w['distant']].wire(),distant);self.assertEqual(self.frame('distant')['candidate'],self.w['distant'])
   if phase=='weak_competitor':self.assertEqual(self.frame('old_revised')['status'],'unqualified_product')
   if phase=='revoke_competitor':self.assertEqual(self.frame('old_revised')['status'],'candidate_only');break
 def test_revoke_descriptor_never_omit_active_factor(self):
  f='object';ident=self.w['axes'][2][0];key=dkey(self.w['tag'],f,ident);prior=full(self.w['body'].owner,key);self.a.update((Revoke(prior.evidence.pins[0]),));self.assertTrue(self.a.blocked);self.assertEqual(self.frame('distant')['status'],'unqualified_factor_roster')
 def test_source_only_ABA_and_stale_frame(self):
  prev=None
  for phase,ops in mutations(self.w):
   if phase=='same_cas_aba':prev=self.frame('distant');st=self.a.state
   self.a.update(ops)
   if phase=='revoke_combo':self.assertEqual(self.frame('missing_mix')['status'],'unobserved_product')
  self.assertEqual(self.a.state[1:],st[1:]);self.assertGreater(self.a.state[0],st[0]);self.assertEqual(self.frame('distant')['candidate'],self.w['distant'])
  with self.assertRaises(ValueError):verify(self.a,self.q['distant'],prev)
 def test_tampered_prior_follower_cannot_reseal(self):
  follower=Adapter(self.w,self.theta);p=next(iter(follower.records));d=dict(follower.records);d.pop(p);follower.records=MappingProxyType(d)
  _,ops=next(mutations(self.w));self.a.update(ops)
  with self.assertRaises(ValueError):follower.follow()
 def test_theta_and_immutable_codebook(self):
  with self.assertRaises(TypeError):self.a.weights['object']=(1.,)*8
  with self.assertRaises(ValueError):self.a.A.setflags(write=True)
  self.a.weights=MappingProxyType({'context':(1.,)*8})
  with self.assertRaises(ValueError):self.a.current()
 def test_numeric_only_reuse_actual_local_source_changes(self):
  priorA=self.a.A;priorO=self.a.O
  for phase,ops in mutations(self.w):
   d=self.a.update(ops)
   if phase=='new_combo':self.assertIs(self.a.A,priorA);self.assertIs(self.a.O,priorO)
   elif phase=='new_identity':self.assertIs(self.a.A,priorA);self.assertIsNot(self.a.O,priorO)
   elif phase in ('new_role','new_context'):self.assertIsNot(self.a.A,priorA);self.assertIs(self.a.O,priorO)
   else:self.assertIs(self.a.A,priorA);self.assertIs(self.a.O,priorO)
   priorA=self.a.A;priorO=self.a.O
 def test_descriptor_revision_same_numeric_anchor_new_marker(self):
  f='object';ident=self.w['axes'][2][0];key=dkey(self.w['tag'],f,ident);old=self.a.banks[2][self.a.axes[2].index(ident)];prev=self.a.O;frame=self.frame('old');source=[(pin,row) for pin,row in self.w['body'].owner._active.values() if row.scope==self.w['tag'] and row.event=='descriptor-'+ident]
  v=random_field(np.random.default_rng(9987));ops=tuple(Write(packet(row.event,row.group,ident,DESC[f],DESCTARGET,EMPTY,v,(self.w['tag'],'registry',0),revision=row.revision+1),row.revision) for pin,row in source)
  d=self.a.update(ops);new=self.a.banks[2][self.a.axes[2].index(ident)]
  self.assertIs(self.a.O,prev);self.assertNotEqual(old.field_sha,new.field_sha);self.assertNotEqual(old.proof_sha,new.proof_sha);self.assertEqual(new.anchor,old.anchor);self.assertTrue(d['numeric_reuse']['object_matrix'])
  with self.assertRaises(ValueError):verify(self.a,self.q['old'],frame)
if __name__=='__main__':unittest.main()

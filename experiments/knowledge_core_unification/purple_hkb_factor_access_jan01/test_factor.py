"""Independent post-lock development-only source and route authority controls."""
import json,unittest
from pathlib import Path
import world
from factor import Theta,Policy,fit,data,score
from evaluate import CurrentBank
from access_guard import route_hint
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from world import packet,EMPTY,descriptor_key
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  x=json.loads(Path('policy.json').read_bytes())['locked'];cls.theta=Theta(**x['theta']);cls.p=x['policies']['learned'];cls.pin=x['theta_sha'];world.SPLITS['held']=(62301,62307)
 def build(self):return world.create(62301)
 def hint(self,b,s,reg,scope,clock):return route_hint(self.theta,self.p,b,reg,scope,clock,s.predicate,(s.context_key,s.context,s.context_pins),(s.role_key,s.role,s.role_pins))
 def test_model_no_identity_parameters(self):
  theta=fit(data('train'));self.assertEqual(theta.pin,self.pin);self.assertEqual(sum(len(x) for x in theta.weights.values()),16)
 def test_actual_route_names_and_missing_descriptor_acquisition(self):
  b,q,reg,scope,clock,pr,ops,w=self.build();s=next(x for x in q if x.true_context is not None and x.true_context.endswith('context-2') and x.true_role.endswith('role-2') and x.kind=='clean');self.assertEqual(self.hint(b,s,reg,scope,clock).status,'factor_abstain');ops[0]();self.assertEqual(self.hint(b,s,reg,scope,clock).status,'factor_abstain');before=b._state();ops[1]();after=b._state();h=self.hint(b,s,reg,scope,clock);self.assertEqual(h.status,'route_proposal_only');self.assertEqual(h.route[0][1],s.true_context);self.assertEqual(h.route[2],s.true_role);self.assertFalse(h.source_authority or h.execution_permitted);self.assertEqual(before[1:],after[1:]);self.assertGreater(after[0],before[0])
 def test_descriptor_duplicate_joint_ambiguity(self):
  b,q,reg,scope,clock,pr,ops,w=self.build();s=q[0];old=s.true_context;new=old.rsplit('-',1)[0]+'-2';f=factual(b.owner,_probe(descriptor_key(reg,'context',old))).paired;tag=scope;ops2=tuple(Write(packet('desc-'+new,f'{tag}-witness-{g}',new,'context-descriptor','descriptor-value',EMPTY,f,reg),None) for g in (0,1));b.write(ops2);h=self.hint(b,s,reg,scope,clock);self.assertEqual(h.status,'factor_abstain');self.assertIsNone(h.route)
 def test_context_conflict_and_role_revoke_veto(self):
  b,q,reg,scope,clock,pr,ops,w=self.build();ops[0]();ops[1]();c=next(s for s in q if s.true_context is not None and s.true_context.endswith('context-1') and s.true_role.endswith('role-0') and s.kind=='clean');r=next(s for s in q if s.true_role is not None and s.true_role.endswith('role-3') and s.true_context.endswith('context-0') and s.kind=='clean');self.assertEqual(self.hint(b,c,reg,scope,clock).status,'route_proposal_only');self.assertEqual(self.hint(b,r,reg,scope,clock).status,'route_proposal_only');ops[2]();self.assertEqual(self.hint(b,c,reg,scope,clock).status,'factor_abstain');ops[3]();self.assertEqual(self.hint(b,r,reg,scope,clock).status,'factor_abstain')
 def test_forged_and_revoked_marker(self):
  b,q,reg,scope,clock,pr,ops,w=self.build();s=q[0];bad=route_hint(self.theta,self.p,b,reg,scope,clock,s.predicate,(s.context_key,q[1].context,s.context_pins),(s.role_key,s.role,s.role_pins));self.assertEqual(bad.status,'marker_unqualified');b.write((Revoke(s.context_pins[0]),));self.assertEqual(self.hint(b,s,reg,scope,clock).status,'marker_unqualified')
 def test_wrong_role_predicate_no_manual_mapping(self):
  b,q,reg,scope,clock,pr,ops,w=self.build();bank=CurrentBank(b,reg,scope,clock,pr);s=q[0];other=next(r for r in pr['rel-b']);self.assertRaises(ValueError,bank.route,s.true_context,other,'rel-a',s.content)
if __name__=='__main__':unittest.main()

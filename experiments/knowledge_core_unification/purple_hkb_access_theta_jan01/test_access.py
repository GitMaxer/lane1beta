"""Post-lock independent dev-only marker-source and frozen-Theta contracts."""
import json,unittest,copy
from pathlib import Path
from theta import Theta,Policy,fit,mark_rows,scores,choose,sha
from access_guard import access_hint
import world
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke
from experiments.knowledge_core_unification.hkb.body import _receipt
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  d=json.loads(Path('policy.json').read_bytes())['locked'];cls.theta=Theta(**d['theta']);cls.policy=Policy(**d['policy']);cls.pin=d['theta_sha'];world.SPLITS['held']=(61301,61307)
 def build(self,seed=61301):return world.create(seed)
 def test_model_train_receipt_only(self):
  t=fit(mark_rows('train'));self.assertEqual(t.pin,self.pin) # marker-only fit reproducible
 def test_frozen_current_marker_all_source_changes(self):
  b,samples,opts,ops,w=self.build();q=samples[0];before=access_hint(self.theta,self.policy,b,q.marker_key,q.marker,q.marker_pins);self.assertEqual(before.status,'route_proposal_only');self.assertEqual(before.route_family,q.route);self.assertFalse(before.source_authority or before.execution_permitted)
  for op in ops:
   assert op().status=='source_and_memory_current';a=access_hint(self.theta,self.policy,b,q.marker_key,q.marker,q.marker_pins);self.assertEqual(a.route_family,before.route_family);self.assertEqual(a.theta_sha,self.pin);self.assertGreater(a.source_epoch,before.source_epoch)
 def test_forged_marker_field_and_pin_refused(self):
  b,samples,*_=self.build();q=samples[0];self.assertEqual(access_hint(self.theta,self.policy,b,q.marker_key,samples[1].marker,q.marker_pins).status,'marker_unqualified');self.assertEqual(access_hint(self.theta,self.policy,b,q.marker_key,q.marker,q.marker_pins[:1]).status,'marker_unqualified')
 def test_content_receipt_not_marker(self):
  from experiments.knowledge_core_unification.hkb.superposition import _probe
  from experiments.knowledge_core_unification.hkb.joint import factual
  b,samples,*_=self.build();q=samples[0];k=q.expected[0];f=factual(b.owner,_probe(k));self.assertEqual(access_hint(self.theta,self.policy,b,k,f.paired,f.evidence.pins).status,'marker_unqualified')
 def test_revoked_marker_never_select(self):
  b,samples,*_=self.build();q=samples[0];p=q.marker_pins[0];b.write((Revoke(p),));x=access_hint(self.theta,self.policy,b,q.marker_key,q.marker,q.marker_pins);self.assertEqual(x.status,'marker_unqualified');self.assertIsNone(x.route_family)
 def test_unknown_family_marker(self):
  b,samples,*_=self.build(61307);q=next(s for s in samples if s.kind=='unknown_family');a=access_hint(self.theta,self.policy,b,q.marker_key,q.marker,q.marker_pins);self.assertEqual(a.status,'route_abstain');self.assertIsNone(a.route_family)
if __name__=='__main__':unittest.main()

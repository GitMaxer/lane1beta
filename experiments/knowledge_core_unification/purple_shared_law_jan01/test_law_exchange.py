import json,unittest
from dataclasses import replace
from types import SimpleNamespace
from ..purple_hkb_deep_law_jan01.histories import request
from ..purple_hkb_fast_tape_jan01.fixture import ops
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.tape_panel import setup
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_hkb_delta_issuance_jan01.issuance import Revoke
from ..hkb.body import _receipt
from .exchange import issue,verify,scope,attach
from .benchmark import prefix_ops
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.w,cls.a=setup(25031,'flat',fit=3,cal=2)
 def test_actual_observed_without_law(self):
  q=((request(self.w.fit[0]),17),);wire=issue(self.a,None,q);r=json.loads(wire)['results'][0];self.assertEqual(r['result']['status'],'observed_fact');self.assertFalse(r['blue']['source_authority']);self.assertTrue(verify(wire,self.a,None,q));self.assertFalse(verify(wire[:-1]+b' ',self.a,None,q))
 def test_fixture_metadata_ignored(self):
  req=request(self.w.fit[0]);q=((req,17),);z=((replace(req,cell=(9,)*6,tag='forged'),17),);self.assertEqual(issue(self.a,None,q),issue(self.a,None,z))
 def test_concrete_type_boundary(self):
  with self.assertRaises(ValueError):attach(SimpleNamespace(gate=self.a.gate,tape=self.a.tape))
 def test_bad_typed_request(self):
  q=((replace(request(self.w.fit[0]),target=('bad',)),17),)
  with self.assertRaises(ValueError):issue(self.a,None,q)
 def test_unqualified_law(self):
  q=((request(self.w.fit[3]),17),);r=json.loads(issue(self.a,None,q))['results'][0];self.assertEqual(r['result']['status'],'stale_or_unqualified_law');self.assertIsNone(r['result']['weights'])
  with self.assertRaises(ValueError):scope(self.a.tape.tape,None)
 def test_stale_wire_after_source_revision(self):
  q=((request(self.w.fit[0]),17),);raw=export(self.a);z=restore(raw,h(raw));wire=issue(z,None,q);z.write(tuple(ops([self.w.fit[3]])));self.assertFalse(verify(wire,z,None,q));self.assertEqual(json.loads(issue(z,None,q))['results'][0]['result']['status'],'observed_fact')
 def test_tombstone_never_filled(self):
  q=((request(self.w.fit[0]),17),);raw=export(self.a);z=restore(raw,h(raw));s=self.w.fit[0];z.write(tuple(Revoke(_receipt(p))for p,r in z.owner._active.values()if r.event==s.tag+'-event-2'));v=json.loads(issue(z,None,q))['results'][0];self.assertEqual(v['result']['status'],'revoked_disputed_or_unknown_exception');self.assertIsNone(v['result']['weights'])
 def test_pending_memory_refusal(self):
  owner=type(self.a.owner).loads(self.a.owner.dumps());z=Body.open(owner,self.a.gate.policy,self.a.gate.allocation()['combined'],tape=True,share_metadata=True);q=((request(self.w.fit[0]),17),);self.assertEqual(z.write(tuple(ops([self.w.fit[3]]))).status,'source_committed_memory_pending');wire=issue(z,None,q);self.assertEqual(json.loads(wire)['results'][0]['result']['status'],'pending_memory');self.assertTrue(verify(wire,z,None,q))

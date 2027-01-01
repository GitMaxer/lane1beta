import unittest,dataclasses
import numpy as np,torch
from nkb3_blue_diagnostics import observe,verify_pins
from test_role_prefix_bridge import Contract
from test_role_window import fixture
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from ziwago.memory import native_knowledge_port as port
from role_window import RoleProtocol

class NewInterop(unittest.TestCase):
 def test_exact_five_source_pins(self):self.assertEqual(verify_pins(),5)
 def test_actual_bridge_fixture_no_action(self):
  a,p=Contract().make();r=observe(a,p);self.assertEqual(r['direct_positive_deliveries'],1);self.assertEqual(r['compact_temporal_diagnostics']['width'],64);self.assertIsNone(r['action']);self.assertFalse(r['native_utility_qualified'])
 def test_source_mismatch_fails(self):
  a,p=Contract().make()
  with self.assertRaises(ValueError):observe(dataclasses.replace(a,activation_source='foreign'),p)
 def test_changed_weight_fails(self):
  a,p=Contract().make();d=dataclasses.replace(p.deliveries[0],applied_weight=0.)
  with self.assertRaises(ValueError):observe(a,dataclasses.replace(p,deliveries=(d,)))
 def test_missing_frame_remains_missing(self):
  a,p=Contract().make();q=dataclasses.replace(p.frames[0],actual_afferents=None);r=observe(a,dataclasses.replace(p,frames=(q,p.frames[1])));self.assertIsNone(r['action']);self.assertFalse(r['compact_temporal_diagnostics']['available'])
 def test_exact_nkb_port_open_admits_original_role_routes(self):
  o,b,v,l=fixture();p=NKB2GeometryPort(o,b,v);before=b.fingerprint();activation=p.adapt(l,[1.,1.],[0.,0.],[.5]*4,dict(object=1.,relation=1.,context=1.),max_budget=2);assert activation.covered_mass==3
  with p.open(l,budget=2,record_dendrites=False):
   with port.knowledge_window(o,torch.ones(64),0) as w:
    protocol=RoleProtocol(o,b,v,l,l.h);f=protocol.admit(o,w);a=f.admission;self.assertEqual(a.input_source,l.h.fingerprint);self.assertEqual(a.activation_source,l.h.fingerprint);self.assertEqual({r.address.role for r in a.routes},{'object','relation','context'});protocol.guard(f,o,w)
  self.assertEqual(b.fingerprint(),before)
 def test_nkb_dormant_resolves_no_forged_route(self):
  o,b,v,l=fixture((1.,0.));p=NKB2GeometryPort(o,b,v);c=p.adapt(l,[1.,0.],[0.,0.],[.5]*4,dict(object=0.,relation=1.,context=0.),max_budget=2);self.assertEqual(c.covered_mass,0.);self.assertIn('relation',c.unresolved);self.assertNotIn(1,c.activation.zones)
if __name__=='__main__':unittest.main()

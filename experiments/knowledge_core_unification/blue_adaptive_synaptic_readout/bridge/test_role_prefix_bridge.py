import unittest,dataclasses
import numpy as np
import torch
from ziwago.memory import native_knowledge_port as port
from ziwago.memory.native_role_resonance import role_session
from test_role_window import fixture,build_prefix
from role_window import RoleProtocol
from physical_window_extension import Delivery,PhysicalFrame,bits,PrefixReceipt
from role_prefix_bridge import observe

class Contract(unittest.TestCase):
 def make(self):
    o,b,v,l=fixture();p=RoleProtocol(o,b,v,l,l.h)
    with role_session(o,b,view=v,lease=l,budget=2,record_dendrites=False):
      with port.knowledge_window(o,torch.ones(64),0) as w:
        f=p.admit(o,w);a=f.admission;p0=a.routes[0];z=p0.zone
        x=torch.zeros(1,64);y=torch.ones(1,64)*.01;delta=y.double()-x.double()
        d=Delivery(11,z,p0.address.record,p0.address.role,p0.tile,a.input_source,p0.geometry,p0.original_weight,p0.original_weight,
                  float(np.linalg.norm(np.frombuffer(p0.geometry.data,dtype=np.float32))),bits(x),bits(y),bits(delta),
                  0.,.08,float(delta.norm()),.8)
        ffs=torch.zeros(2,1,64);ffs[z]=y
        frame=PhysicalFrame(11,(0,1),bits(torch.ones(2,1,4)),bits(torch.ones(1,4)),bits(torch.full((1,4),z,dtype=torch.int64)),
               bits(torch.full((1,4),z,dtype=torch.int64)),bits(torch.ones(2)),bits(ffs),None)
        frame2=dataclasses.replace(frame,tick=12)
        p=PrefixReceipt(id(o),a.position,a.start,12,a.input_source,a.bank,a.revision,a.ca3,(),(frame,frame2),(d,))
        return a,p
 def test_strict_bridge_no_action(self):
    a,p=self.make();r=observe(a,p)
    self.assertFalse(r['native_utility_qualified']);self.assertIsNone(r['action'])
    self.assertEqual(r['direct_positive_deliveries'],1);self.assertEqual(sum(c['previous_positive'] for c in r['candidates']),1)
    self.assertTrue(r['compact_temporal_diagnostics']['available'])
    self.assertEqual(r['compact_temporal_diagnostics']['width'],64)
    self.assertFalse(r['numeric_ca3_available'])
 def test_source_mismatch_fails(self):
    a,p=self.make()
    with self.assertRaises(ValueError):observe(dataclasses.replace(a,activation_source='foreign'),p)
 def test_lease_weight_mismatch(self):
    a,p=self.make();d=dataclasses.replace(p.deliveries[0],applied_weight=p.deliveries[0].original_weight/2)
    with self.assertRaises(ValueError):observe(a,dataclasses.replace(p,deliveries=(d,)))
 def test_missing_basal_is_explicit(self):
    a,p=self.make();f=dataclasses.replace(p.frames[0],actual_afferents=None)
    r=observe(a,dataclasses.replace(p,frames=(f,p.frames[1])))
    self.assertFalse(r['compact_temporal_diagnostics']['available']);self.assertIsNone(r['action'])
 def test_real_ca3_context_check(self):
    a,p=self.make();r=observe(a,p,ca3=np.ones(64,dtype=np.float32),ca3_axis=np.ones(64,dtype=np.float32))
    self.assertTrue(r['numeric_ca3_available'])
    with self.assertRaises(ValueError):observe(a,p,ca3=np.zeros(64),ca3_axis=np.ones(64))
 def test_changed_afferent_capture_refused(self):
    a,p=self.make();f=dataclasses.replace(p.frames[0],actual_afferents=bits(torch.zeros(2,1,64)))
    with self.assertRaises(ValueError):observe(a,dataclasses.replace(p,frames=(f,p.frames[1])))
if __name__=='__main__':unittest.main()

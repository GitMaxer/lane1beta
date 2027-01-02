"""Current exact Orange prepared-role ABI against GOA detached native triplets.

No runtime/physiology/tick call, no actual acquisition claim: existing
GOA Harness is explicit synthetic Event component fixture. Independently
read-only pinned Orange code is external, never vendored here. Source
association and Orange ranking are NOT proved by this parity.
"""
from pathlib import Path
import os,sys,importlib.util
from hashlib import sha1,sha256
import unittest
from .test_nested_handoff import Harness,load
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort

ORANGE_BLOB='6ed5d533555de4ef0f04d89c3d59cc4794e1c891'
ORANGE_SOURCE_SHA256='9f99bd3690d35e38ede7ce68e71770d8bc448d8a825ae85cb9ae0e4d9855cae1'

def bridge():
    p=os.environ.get('GOA_ORANGE_ROLE_BRIDGE_FILE')
    if not p:return None
    p=Path(p);raw=p.read_bytes()
    if sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=ORANGE_BLOB or sha256(raw).hexdigest()!=ORANGE_SOURCE_SHA256:
        raise ValueError('exact reviewed Orange source required')
    spec=importlib.util.spec_from_file_location('goa_current_orange_role_bridge_reference',p)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

class CurrentOrangeRoleTransportOptional(unittest.TestCase):
    def setUp(self):
        self.core=load();self.orange=bridge()
        if self.core is None or self.orange is None:self.skipTest('exact pinned U16 and Orange role bridge required')
    def test_exact_common_role_triplets_and_context_boundary(self):
        x=Harness(self.core);g=x.guard();t=x.issue(g);goa=g.consume(t)
        before=x.bank.fingerprint();port=NKB2GeometryPort(x.owner,x.bank,x.view)
        n=0
        for item,step in zip(x.inputs,goa.steps,strict=True):
            # Independently validate original live GOA lease before passing
            # its role addresses to Orange's low-level structural preparation.
            h=x.view.validate(item.lease,owner=x.owner,bank=x.bank)
            prepared=self.orange.prepare_native_read(port,item.lease.addresses,atlas_digest=goa.envelope.seal)
            self.assertEqual(prepared.source,h.fingerprint)
            self.assertEqual((prepared.lease.lineage,prepared.lease.bank_revision,prepared.lease.context_epoch),
                             (item.lease.lineage,item.lease.bank_revision,item.lease.context_epoch))
            self.assertEqual(prepared.bank_fingerprint,before)
            # Orange RolePin does NOT bind weights or actual source authority.
            # Independently same actual current stock plan/Activation gives
            # the same route, lane bytes, weight and ordering.
            original_plan=port.plan(prepared.lease,item.activation)
            self.assertFalse(original_plan.deferred)
            self.assertEqual(tuple(p.role for p in prepared.role_pins),('object','relation','context'))
            for role,lane,route,address in zip(prepared.role_pins,step.routes,original_plan.routes,item.lease.addresses,strict=True):
                self.assertEqual((role.role,role.key,role.page_revision,role.page_sha,role.event,role.field_sha,role.zone,role.lane_sha),
                                 (lane.kind,lane.page_key,lane.page_revision,lane.page_sha,lane.page_event,address.field_sha,lane.zone,sha256(lane.values64).hexdigest()))
                self.assertEqual((route.address.role,route.address.key,route.zone,route.lane.weight,route.lane.values.astype('<f4',copy=False).tobytes()),
                                 (lane.kind,lane.page_key,lane.zone,lane.weight,lane.values64))
                n+=1
        self.assertEqual(n,15)
        self.assertFalse(goa.execution_permitted or goa.write_permitted)
        self.assertEqual(x.bank.fingerprint(),before)
        first=x.inputs[0].lease
        with self.assertRaises(ValueError):self.orange.prepare_native_read(port,first.addresses[::-1],atlas_digest=goa.envelope.seal)
        alt=NKB2GeometryPort(x.owner,x.bank,CoordinateView(x.owner,x.bank))
        with self.assertRaises(ValueError):self.orange.prepare_native_read(alt,first.addresses,atlas_digest=goa.envelope.seal)
        # Recomposition from still-current Page addresses can produce a NEW
        # context lease, even when original GOA lease is stale. Never use as
        # substitute for fresh GOA proof/cut/source requalification.
        x.view.reset_context()
        with self.assertRaises(ValueError):x.view.validate(first,owner=x.owner,bank=x.bank)
        new=self.orange.prepare_native_read(port,first.addresses,atlas_digest=goa.envelope.seal)
        self.assertEqual(new.lease.context_epoch,first.context_epoch+1)
        self.assertEqual(new.source,first.h.fingerprint)
        self.assertEqual(x.bank.fingerprint(),before)
        print('GOA_ORANGE_CURRENT_ABI',dict(fixture_only=True,ordered_role_triplets=len(goa.steps),role_pins=n,
            actual_activation_plan_parity=True,ordered_role_controls=2,stale_original_lease_refused=True,
            new_recomposition_context_epoch_not_authority=True,physical_ticks=0,execution_permitted=False,
            production_association_permitted=False))

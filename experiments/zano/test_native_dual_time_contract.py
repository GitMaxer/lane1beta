"""Wave40 regressions for the two independently reproduced Wave36 failures."""
import unittest
from dataclasses import fields
from types import MethodType
from unittest.mock import patch

import torch

from dual_time import Epoch
from native_dual_time import HeldInput, replay
from ziwago.cortex.moe_cortex import CorticalSynapticMesh


def fixture():
    o=CorticalSynapticMesh(2,8,seed=36,connections_per_source=2)
    h=HeldInput(Epoch(0,8),torch.zeros(2,1,8),torch.ones(2),
                torch.tensor([[1.,0.,0.],[1.,0.,0.]]),.5,1.)
    return o,[h]


class NativeDualTimeContracts(unittest.TestCase):
    def test_instance_override_cannot_be_skipped(self):
        for enabled in (False,True):
            owner,schedule=fixture()
            called=[]
            native=CorticalSynapticMesh.integrate
            def integrate(self,*args,**kwargs):
                called.append(1)
                return native(self,*args,**kwargs)
            owner.integrate=MethodType(integrate,owner)
            with self.assertRaisesRegex(ValueError,"unsupported owner"):
                replay(owner,schedule,enabled=enabled)
            self.assertEqual(called,[])
            self.assertEqual(owner.total_steps,0)

    def test_class_override_rejected(self):
        owner,schedule=fixture()
        with patch.object(CorticalSynapticMesh,"integrate") as callback:
            with self.assertRaisesRegex(ValueError,"unsupported owner"):
                replay(owner,schedule,enabled=True)
            callback.assert_not_called()

    def test_execution_mode_rejected_before_torch_ops(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self,*args,**kw):
                raise AssertionError("unexpected dispatched op")
        owner,schedule=fixture()
        with Mode(),self.assertRaisesRegex(ValueError,"unsupported owner"):
            replay(owner,schedule,enabled=True)
        with torch.autocast("cpu"),self.assertRaisesRegex(ValueError,"unsupported owner"):
            replay(owner,schedule,enabled=True)
        with torch.inference_mode(),self.assertRaisesRegex(ValueError,"unsupported owner"):
            replay(owner,schedule,enabled=True)

    def test_alias_and_unknown_state_rejected(self):
        owner,schedule=fixture()
        owner.eligibility=owner.zone_connection_weights.view_as(owner.eligibility)
        with self.assertRaisesRegex(ValueError,"aliased native"):
            replay(owner,schedule,enabled=True)
        owner,schedule=fixture()
        owner.unregistered_metadata={}
        with self.assertRaisesRegex(ValueError,"unsupported owner"):
            replay(owner,schedule,enabled=True)
        owner,schedule=fixture()
        owner.population_state=torch.zeros(1,16)[:,:8]
        with self.assertRaisesRegex(ValueError,"storage"):
            replay(owner,schedule,enabled=True)

    def test_mutable_fields_and_telemetry_are_tick_isolated(self):
        for enabled in (False,True):
            owner,schedule=fixture()
            out=replay(owner,schedule,enabled=enabled,capture=True)
            if enabled:
                self.assertEqual(out.trace_only_ticks,7)
            for field in fields(out.frames[0]):
                v=getattr(out.frames[0],field.name)
                if not torch.is_tensor(v):
                    continue
                tensors=[getattr(f,field.name) for f in out.frames]
                self.assertEqual(len({t.untyped_storage().data_ptr() for t in tensors}),8,field.name)
                after=tensors[1].clone()
                tensors[0].fill_(123)
                self.assertTrue(torch.equal(tensors[1],after),field.name)
            out.frames[0].telemetry["tamper"]=42.
            self.assertEqual(out.frames[1].telemetry,{})
            self.assertEqual(out.owner.last_telemetry,{})
            self.assertEqual(owner.total_steps,0)

    def test_selective_capture_is_exact_and_nonplastic_trace_still_advances(self):
        owner,schedule=fixture()
        owner.eligibility.fill_(3.)
        owner.recurrent_eligibility.fill_(2.)
        ticks=frozenset((0,2,7))
        full=replay(owner,schedule,capture=True,capture_ticks=ticks)
        fast=replay(owner,schedule,enabled=True,capture=True,capture_ticks=ticks)
        self.assertEqual(fast.trace_only_ticks,7)
        for a,b in zip(full.frames,fast.frames):
            for field in fields(a):
                x,y=getattr(a,field.name),getattr(b,field.name)
                if torch.is_tensor(x):
                    self.assertTrue(torch.equal(x,y),field.name)
                else:
                    self.assertEqual(x,y)
            self.assertEqual(b.zonal_eligibility is not None,b.tick_id in ticks)
            self.assertEqual(b.recurrent_eligibility is not None,b.tick_id in ticks)
        self.assertTrue(torch.equal(full.owner.eligibility,fast.owner.eligibility))
        self.assertTrue(torch.equal(full.owner.recurrent_eligibility,fast.owner.recurrent_eligibility))
        self.assertLess(float(fast.owner.eligibility.max()),float(fast.frames[0].zonal_eligibility.max()))
        for mask,capture in ((frozenset({8}),True),(frozenset({False}),True),({0},True),(ticks,False)):
            with self.assertRaisesRegex(ValueError,"capture clock"):
                replay(owner,schedule,enabled=True,capture=capture,capture_ticks=mask)


if __name__=="__main__":
    unittest.main()

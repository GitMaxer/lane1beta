"""Stock role-plan compatibility and receiver receipt schema controls.

All Event values in these tests are explicitly synthetic admission fixtures;
we do not instantiate an organism, run a physical tick, or claim delivery.
"""
from copy import deepcopy
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

from .goa_native import NativeBinding, native_page_geometry
from .goa_native_bridge import request_from_reason
from .stock_role_transport import match_stock_role_plan, audit_stock_window
from .test_goa_native_bridge import (world_fixture, extraction, proof, owner,
                                     CUE)
from .proofs import Query
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore, Layout, HarmonicCode, Event
from ziwago.memory.native_knowledge_coordinates import CoordinateView

class LocalOwner:
    def __init__(self,zones):
        self.moe_cortex=SimpleNamespace(n_columns=zones)


class Fixture:
    def __init__(self, *, tiles=(("object",0),("relation",0),("context",0)),
                 weight=None, inactive=False, world=None):
        self.world=world_fixture() if world is None else world
        self.view=extraction(self.world)
        self.proof=proof(self.world,self.view,Query("a","h","c"))
        req=request_from_reason(self.view,self.proof,cue64=CUE,operator="typed-chain",uncertainty=.1)
        self.fact,=req.support
        self.bank=NativeKnowledgeCore(2,Layout())
        self.native=LocalOwner(2)
        r=np.random.default_rng(20270102)
        self.code=HarmonicCode.from_fields(self.bank.layout,tuple(r.normal(size=n) for n in self.bank.layout.roles))
        act=self.bank.plan(self.code,(1.,0.),(0.,0.),(0.,)*4,1)
        assert self.bank.acquire("page-h0",self.code,act,Event(self.code.fingerprint,1,0,1,1,.9,True))
        self.page,=self.bank.pages
        self.coordinates=CoordinateView(self.native,self.bank)
        addresses=tuple(self.coordinates.address(self.page.key,role) for role in ("object","relation","context"))
        self.lease=self.coordinates.compose(*addresses)
        self.activation=self.bank.plan(self.code,(0.,1.) if inactive else (1.,0.),(0.,0.),(0.,)*4,1)
        # Fixture owner explicitly supplies identity association. This is not
        # a production HKB/native acquisition join and never inferred by cosine.
        self.binding=NativeBinding(self.fact,self.page.key,self.page.revision,self.page.fingerprint,
            self.page.event,self.page.zone,tiles,self.activation.weights[0] if weight is None else weight)
        def resolve(f):
            if f!=self.fact:return ()
            page,=self.bank.pages
            return native_page_geometry(self.binding,page)
        self.authority=owner(lambda:self.world,self.view,self.proof,resolve)
        self.adapter=self.authority.readout()
        self.before=self.bank.fingerprint()

    def qualify(self,snapshot,native,bank):
        return snapshot==self.authority.snapshot() and native is self.native and bank is self.bank

    def match(self,**kwargs):
        ticket=self.adapter.issue(self.authority.request)
        opts=dict(owner=self.native,bank=self.bank,view=self.coordinates,lease=self.lease,
                  activation=self.activation,qualify_owner=self.qualify)
        opts.update(kwargs)
        return match_stock_role_plan(self.adapter,ticket,**opts)

    def audit(self,match,window,**kwargs):
        opts=dict(owner=self.native,bank=self.bank,view=self.coordinates,lease=self.lease,
                  current_snapshot=self.authority.snapshot,qualify_owner=self.qualify,max_gain=.1)
        opts.update(kwargs)
        return audit_stock_window(match,window,**opts)


def synthetic_window(match, *, zero=()):
    start=10;position=0;ticks=3;z=match.active[0]
    rows=[dict(record=p.page_key,role=p.kind,zone=p.zone,geometry=p.geometry_sha) for p in match.routes]
    data=dict(role_addressed=True,acquired=True,phase_calibrated=False,activation_source=match.source,
         operator_calls=0,deferred=[],eligible_pairs=list(match.pairs),active=list(match.active),
         weights=list(match.weights),energy=list(match.energy),ca3="c"*64,start=start,
         position=position,ticks=ticks,frames=[],deliveries=[],resonances=rows,undelivered=[])
    observed=set()
    for t in range(start+1,start+ticks+1):
        p=match.routes[(t-start-1+5*position+3*z)%len(match.routes)]
        e=match.energy[z];bnorm=1.
        dose=0. if t in zero else bnorm*min(.1,match.gain[z])*min(e,match.energy[z])*p.weight
        data['frames'].append(dict(tick=t,spikes="d"*64,mesh="e"*64,final_source="f"*64,active=[z]))
        data['deliveries'].append(dict(tick=t,zone=z,record=p.page_key,kind=p.kind,tile=p.tile,
              geometry=p.geometry_sha,base="a"*64,afferent="b"*64 if dose else "a"*64,
              dose=dose,lane_count=len(match.routes),base_norm=bnorm,energy=e))
        if dose:observed.add((p.page_key,p.kind))
    data['undelivered']=[r for r in rows if (r['record'],r['role']) not in observed]
    return data


class StockRole(unittest.TestCase):
    def test_exact_three_role_native_stock_plan_current_owner(self):
        f=Fixture();match=f.match()
        self.assertEqual(tuple(p.kind for p in match.routes),("object","relation","context"))
        self.assertTrue(all(p.fact==f.fact for p in match.routes))
        self.assertFalse(match.execution_permitted)
        self.assertEqual(f.bank.fingerprint(),f.before)
        self.assertEqual(match.lineage,f.lease.lineage)

    def test_actual_pinned_hkb_map_join_and_stock_plan(self):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path or not Path(path).is_file():
            self.skipTest("set GOA_HKB_ULTIMATE_CORE to pinned a262b357b/hkb/core.py")
        name="goa_stock_hkb_ultimate_fixture"
        spec=importlib.util.spec_from_file_location(name,path)
        mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
        f=Fixture(world=world_fixture(mod.Map,mod.Role,mod.Fact));match=f.match()
        original=f.world.version
        self.assertEqual(match.request.snapshot.generation,original)
        self.assertEqual(tuple(p.kind for p in match.routes),("object","relation","context"))
        self.assertEqual(match.request.support[0].source,"source-head")
        self.assertEqual(f.bank.fingerprint(),f.before)
        # Actual immutable Map revision, native bank unchanged. Detached
        # capture can no longer be compared as a current source receipt.
        old=f.world.records["h0"]
        f.world=f.world.revise(retract=(old.key,),add=(replace(old,source="changed"),))
        self.assertNotEqual(f.world.version,original)
        with self.assertRaisesRegex(ValueError,"stale graph/native"):
            f.audit(match,synthetic_window(match))
        self.assertEqual(f.bank.fingerprint(),f.before)

    def test_reorder_extra_and_inactive_refusals(self):
        fixtures=[Fixture(tiles=(("relation",0),("object",0),("context",0))),
                  Fixture(tiles=(("object",0),("relation",0),("context",0),("object×relation",0))),
                  Fixture(inactive=True),Fixture(weight=.01)]
        for f in fixtures:
            with self.subTest(f=f.binding.tiles),self.assertRaises(ValueError):
                f.match()
            self.assertEqual(f.bank.fingerprint(),f.before)

    def test_foreign_owner_binding_even_equal_geometry(self):
        f=Fixture()
        with self.assertRaisesRegex(ValueError,"association"):
            f.match(owner=LocalOwner(2))
        with self.assertRaisesRegex(ValueError,"association"):
            f.match(qualify_owner=None)
        self.assertEqual(f.bank.fingerprint(),f.before)

    def test_stale_native_coordinate_and_graph_generation(self):
        f=Fixture()
        self.assertTrue(f.bank.learn(f.activation,Event(f.code.fingerprint,2,0,1,1,.9,True)))
        with self.assertRaisesRegex(ValueError,"stale or foreign coordinate"):
            f.match()
        f=Fixture()
        f.world.version="changed-generation"
        with self.assertRaises(ValueError):
            f.match()

    def test_stock_window_count_and_no_hash_only_local_event(self):
        f=Fixture();match=f.match()
        row=synthetic_window(match);a=f.audit(match,row)
        self.assertEqual((a.planned_roles,a.positive_roles,a.checked_deliveries,a.positive_deliveries),(3,3,3,3))
        self.assertEqual((a.matched_event_rows,a.matched_event_roles),(0,0))
        self.assertFalse(a.event_rows_supplied or a.execution_permitted)
        self.assertEqual(f.bank.fingerprint(),f.before)

    def test_zero_dose_not_counted_and_event_counts_require_own_mesh(self):
        f=Fixture();match=f.match();row=synthetic_window(match,zero=(12,))
        # Synthetic receiver/Event schema fixture only, NOT physical evidence.
        z=match.active[0]
        e=(Event(match.source,11,z,1,1,.9,True,"page-h0"),
           Event(match.source,12,z,5,5,.9,True,"page-h0"),
           Event(match.source,13,z,5,0,.9,True,"page-h0"))
        a=f.audit(match,row,events=e)
        self.assertEqual((a.positive_roles,a.positive_deliveries),(2,2))
        self.assertEqual((a.matched_event_rows,a.matched_event_roles),(1,1))
        self.assertFalse(a.execution_permitted)

    def test_adversarial_frame_and_physical_receipt_controls(self):
        f=Fixture();match=f.match();good=synthetic_window(match)
        mutations=[lambda r:r.update(phase_calibrated=True),
                   lambda r:r.update(acquired=False),
                   lambda r:r.update(activation_source="a"*64),
                   lambda r:r['resonances'].reverse(),
                   lambda r:r['frames'][0].update(tick=12),
                   lambda r:r['deliveries'][0].update(zone=1),
                   lambda r:r['deliveries'][0].update(kind="other"),
                   lambda r:r['deliveries'][0].update(geometry="a"*64),
                   lambda r:r['deliveries'][0].update(dose=1.0),
                   lambda r:r['deliveries'][0].update(afferent="a"*64),
                   lambda r:r['deliveries'][0].update(dose=0.),
                   lambda r:r['deliveries'][0].update(energy=.01),
                   lambda r:r['deliveries'][0].update(lane_count=2),
                   lambda r:r['deliveries'][1].update(tick=11),
                   lambda r:r['frames'][0].update(active=[]),
                   lambda r:r['undelivered'].append(r['resonances'][0]),
                   lambda r:r['eligible_pairs'].clear(),
                   lambda r:r['frames'].pop()]
        for i,mutate in enumerate(mutations):
            with self.subTest(i=i),self.assertRaises(ValueError):
                row=deepcopy(good);mutate(row);f.audit(match,row)
        self.assertEqual(f.bank.fingerprint(),f.before)

    def test_stale_and_forged_event_refusals(self):
        f=Fixture();match=f.match();row=synthetic_window(match);z=match.active[0]
        event=Event(match.source,11,z,1,1,.9,True,"page-h0")
        for events in ((event,event),(replace(event,source="b"*64),),
                       (replace(event,read_record="foreign"),),
                       (replace(event,tick=10),)):
            with self.assertRaises(ValueError):
                f.audit(match,row,events=events)
        f.world.version="new-generation"
        with self.assertRaisesRegex(ValueError,"stale graph/native"):
            f.audit(match,row)


if __name__ == '__main__':
    unittest.main()

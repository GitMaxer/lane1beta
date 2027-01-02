"""Ordered graph-to-stock multi-lease preflight, no physical ticks.

Native Page event values are synthetic fixtures; an independent source join
is explicitly supplied by the fixture owner. No answer/delivery is measured.
"""
from dataclasses import replace
from itertools import permutations
import importlib.util
import os
from pathlib import Path
import sys
import unittest

import numpy as np

from .goa_native import NativeBinding, native_page_geometry
from .goa_native_bridge import request_from_reason
from .proofs import Query,Rule
from .stock_role_sequence import LeaseInput, match_stock_sequence
from .test_goa_native_bridge import (world_fixture, extraction, proof, owner, CUE)
from .test_extraction import Fact
from .test_stock_role_transport import LocalOwner
from ziwago.memory.native_knowledge_core import (NativeKnowledgeCore, Layout,
                                                  HarmonicCode, Event)
from ziwago.memory.native_knowledge_coordinates import CoordinateView, plan_role_read


class SequenceFixture:
    def __init__(self, *, hkb=None,direct_n=0):
        force=True
        if direct_n:
            self.world=world_fixture(extra=tuple(Fact(f"h{i}","ctx","a","h","c",f"source-h{i}")
                                            for i in range(1,direct_n)))
            self.rules=();qualify=None;force=False
        elif hkb is None:
            self.world=world_fixture()
            self.rules=(Rule("pq-h","h",("p","q"),("g","g")),)
            def qualify(world,result,rule):
                # Explicit synthetic law authority, no inferred qualification.
                return world is self.world and result.status=="derived" and rule==self.rules[0]
        else:
            self.world=world_fixture(hkb.Map,hkb.Role,hkb.Fact)
            law=hkb.Law("pq-h",("p","q"),"h",("g","g"),("fit-source",))
            self.rules=(Rule.from_hkb(self.world,law,"a"),)
            def qualify(world,result,rule):
                answer=hkb.read(world,(law,),"ctx",result.query.subject)
                return (Rule.from_hkb(world,law,result.query.subject)==rule and
                        answer.status=="supported" and answer.values==("c",))
        self.graph=extraction(self.world)
        self.result=proof(self.world,self.graph,Query("a","h","c"),self.rules,force=force)
        assert self.result.status==("fact" if direct_n else "derived")
        request=request_from_reason(self.graph,self.result,cue64=CUE,
                                    operator="typed-chain",uncertainty=.1)
        self.native=LocalOwner(1);self.bank=NativeKnowledgeCore(1,Layout(),capacity=max(4,len(request.support)))
        rng=np.random.default_rng(20270102);self.codes={}
        # Actual stock NativeKnowledgeCore geometry, synthetic Event values.
        for i,f in enumerate(request.support):
            h=HarmonicCode.from_fields(self.bank.layout,tuple(rng.normal(size=n) for n in self.bank.layout.roles))
            a=self.bank.plan(h,(1.,),(0.,),(0.,)*4,1)
            assert self.bank.acquire("page-"+f.id,h,a,Event(h.fingerprint,i+1,0,1,1,.9,True))
            self.codes[f.id]=h
        self.coordinates=CoordinateView(self.native,self.bank)
        self.bindings={};inputs=[];i=0
        witness,=self.result.witnesses
        for hi,hop in enumerate(witness.hops):
            for ri,receipt in enumerate(hop.receipts):
                fact=request.support[i];i+=1
                assert receipt.id==fact.id
                page=next(p for p in self.bank.pages if p.key=="page-"+fact.id)
                lease=self.coordinates.compose(*(self.coordinates.address(page.key,r) for r in ("object","relation","context")))
                a=self.bank.plan(self.codes[fact.id],(1.,),(0.,),(0.,)*4,1)
                self.bindings[fact.id]=NativeBinding(fact,page.key,page.revision,page.fingerprint,page.event,page.zone,
                    (("object",0),("relation",0),("context",0)),a.weights[0])
                inputs.append(LeaseInput(hi,ri,fact.id,lease,a))
        self.inputs=tuple(inputs)
        def resolve(fact):
            b=self.bindings.get(fact.id)
            if b is None:return ()
            p=next(x for x in self.bank.pages if x.key==b.page_key)
            return native_page_geometry(b,p)
        self.authority=owner(lambda:self.world,self.graph,self.result,resolve,self.rules,
                             qualify=qualify,force=force)
        self.before=self.bank.fingerprint();self.graph_before=self.world.version

    def join(self,snapshot,owner,bank):
        return snapshot==self.authority.snapshot() and owner is self.native and bank is self.bank

    def run(self,**kwargs):
        adapter=self.authority.readout();ticket=adapter.issue(self.authority.request)
        opts=dict(result=self.result,inputs=self.inputs,owner=self.native,bank=self.bank,
                  view=self.coordinates,qualify_owner=self.join)
        opts.update(kwargs)
        try:return match_stock_sequence(adapter,ticket,**opts)
        finally:
            # Both successful and failed preflights consume/discard the lease.
            try:adapter.consume(ticket)
            except ValueError:pass
            else:raise AssertionError("preflight ticket remained reusable")


class OrderedStockSequence(unittest.TestCase):
    def test_exact_2hop_3receipt_9role_plan(self):
        f=SequenceFixture();s=f.run()
        self.assertEqual((s.hops,len(s.steps),s.lane_count,s.stock_plan_calls),(2,3,9,3))
        # Independent direct stock call: compare all nine actual lane bytes,
        # page/version/event, role, tile, weight and zone again outside matcher.
        for step, item in zip(s.steps,f.inputs):
            stock=plan_role_read(f.coordinates,item.lease,item.activation)
            self.assertEqual(stock.lineage,step.stock.lineage)
            for p,r in zip(step.stock.routes,stock.routes,strict=True):
                self.assertEqual((p.page_key,p.page_revision,p.page_sha,p.page_event,p.zone,p.kind,p.tile,p.weight,p.values64),
                    (r.address.key,r.address.revision,r.address.page_sha,r.address.event,r.zone,r.lane.kind,r.lane.index,r.lane.weight,r.lane.values.tobytes()))
        self.assertEqual(tuple((x.hop,x.receipt,x.fact.id,x.fact.source) for x in s.steps),
            ((0,0,"p0","source-p0"),(0,1,"p1","source-p1"),(1,0,"q0","source-q")))
        self.assertEqual(tuple(x.id for x in s.request.guards),("g0",))
        self.assertTrue(all(tuple(p.kind for p in x.stock.routes)==("object","relation","context") for x in s.steps))
        self.assertTrue(all(p.fact==x.fact for x in s.steps for p in x.stock.routes))
        self.assertEqual(len({x.stock.lineage for x in s.steps}),3)
        self.assertEqual(len({x.stock.bank_revision for x in s.steps}),1)
        self.assertFalse(s.execution_permitted or hasattr(s,"ticks"))
        self.assertEqual(f.bank.fingerprint(),f.before)
        self.assertEqual(f.world.version,f.graph_before)

    def test_all_order_permutations_only_identity_accepts(self):
        f=SequenceFixture();accepted=[]
        for order in permutations(range(3)):
            inputs=tuple(f.inputs[i] for i in order)
            try:s=f.run(inputs=inputs)
            except ValueError:continue
            self.assertEqual(s.lane_count,9);accepted.append(order)
        self.assertEqual(accepted,[(0,1,2)])
        self.assertEqual(f.bank.fingerprint(),f.before)

    def test_relabelled_permutations_cannot_hide_swapped_lease(self):
        f=SequenceFixture();accepted=[]
        for order in permutations(range(3)):
            inputs=tuple(replace(x,lease=f.inputs[i].lease,activation=f.inputs[i].activation)
                         for x,i in zip(f.inputs,order))
            try:s=f.run(inputs=inputs)
            except ValueError:continue
            self.assertEqual(s.lane_count,9);accepted.append(order)
        self.assertEqual(accepted,[(0,1,2)])
        self.assertEqual(f.bank.fingerprint(),f.before)

    def test_duplicate_missing_extra_guard_and_budget_refuse(self):
        f=SequenceFixture();a,b,c=f.inputs
        variants=((a,a,c),(a,b),(a,b,c,c),
                  (a,replace(b,lease=a.lease,activation=a.activation),c),
                  (a,b,replace(c,fact_id="g0")))
        for x in variants:
            with self.subTest(inputs=tuple(i.fact_id for i in x)),self.assertRaises(ValueError):
                f.run(inputs=x)
        with self.assertRaisesRegex(ValueError,"budget|required"):
            f.run(max_leases=2)
        self.assertEqual(f.bank.fingerprint(),f.before)

    def test_exact_payload_and_lease_budget_boundary(self):
        f=SequenceFixture(direct_n=21);s=f.run()
        self.assertEqual((s.hops,len(s.steps),s.lane_count),(1,21,63))
        self.assertTrue(all(step.hop==0 for step in s.steps))
        self.assertEqual(tuple(step.receipt for step in s.steps),tuple(range(21)))
        self.assertEqual(s.lane_count*256,16128)
        self.assertEqual(f.bank.fingerprint(),f.before)
        f=SequenceFixture(direct_n=22)
        with self.assertRaisesRegex(ValueError,"geometry budget exceeded"):
            f.run()
        self.assertEqual(f.bank.fingerprint(),f.before)

    def test_incomplete_or_reordered_role_group_refuse_all(self):
        for tiles in ((("object",0),("relation",0)),
                      (("relation",0),("object",0),("context",0)),
                      (("object",0),("relation",0),("context",0),("object×relation",0))):
            f=SequenceFixture();f.bindings["q0"]=replace(f.bindings["q0"],tiles=tiles)
            with self.subTest(tiles=tiles),self.assertRaises(ValueError):
                f.run()
            self.assertEqual(f.bank.fingerprint(),f.before)

    def test_deferred_last_stock_plan_refuses_without_partial_return(self):
        f=SequenceFixture();a,b,c=f.inputs
        inactive=f.bank.plan(f.codes[c.fact_id],(0.,),(0.,),(0.,)*4,1)
        self.assertEqual(inactive.zones,())
        with self.assertRaisesRegex(ValueError,"incomplete"):
            f.run(inputs=(a,b,replace(c,activation=inactive)))
        self.assertEqual(f.bank.fingerprint(),f.before)

    def test_stale_native_and_hkb_generation(self):
        f=SequenceFixture();last=f.inputs[-1]
        self.assertTrue(f.bank.learn(last.activation,Event(f.codes[last.fact_id].fingerprint,4,0,1,1,.9,True)))
        with self.assertRaisesRegex(ValueError,"stale"):
            f.run()
        f=SequenceFixture();f.world.version="new-generation"
        with self.assertRaises(ValueError):
            f.run()

    def test_owner_join_and_context_epoch_change_mid_sequence(self):
        f=SequenceFixture()
        with self.assertRaisesRegex(ValueError,"association"):
            f.run(qualify_owner=None)
        with self.assertRaisesRegex(ValueError,"association"):
            f.run(owner=LocalOwner(1))
        f=SequenceFixture();n=[0]
        def change(snapshot,owner,bank):
            n[0]+=1
            # Adversarial callback violates read-only contract; a mid-plan
            # context reset must invalidate earlier coordinate leases.
            if n[0]==3:f.coordinates.reset_context()
            return f.join(snapshot,owner,bank)
        with self.assertRaisesRegex(ValueError,"stale"):
            f.run(qualify_owner=change)
        self.assertEqual(f.bank.fingerprint(),f.before)

    def test_forged_hop_source_or_proof_key_refused(self):
        f=SequenceFixture();w,=f.result.witnesses;h=w.hops[0]
        bad=replace(h,receipts=(replace(h.receipts[0],source="foreign"),*h.receipts[1:]))
        for r in (replace(f.result,witnesses=(replace(w,hops=(bad,*w.hops[1:])),)),
                  replace(f.result,reason="tampered")):
            with self.assertRaisesRegex(ValueError,"proof pin"):
                f.run(result=r)

    def test_actual_hkb_map_supported_law_stock_sequence_and_live_revision(self):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path or not Path(path).is_file():
            self.skipTest("set GOA_HKB_ULTIMATE_CORE to pinned a262b357b/hkb/core.py")
        name="goa_sequence_hkb_ultimate_fixture"
        spec=importlib.util.spec_from_file_location(name,path);hkb=importlib.util.module_from_spec(spec)
        sys.modules[name]=hkb;spec.loader.exec_module(hkb)
        f=SequenceFixture(hkb=hkb);s=f.run()
        self.assertEqual((s.hops,len(s.steps),s.lane_count),(2,3,9))
        old=f.world.records["p1"]
        f.world=f.world.revise(retract=(old.key,),add=(replace(old,source="changed"),))
        self.assertNotEqual(f.world.version,f.graph_before)
        with self.assertRaisesRegex(ValueError,"foreign/stale"):
            f.run()
        self.assertEqual(f.bank.fingerprint(),f.before)

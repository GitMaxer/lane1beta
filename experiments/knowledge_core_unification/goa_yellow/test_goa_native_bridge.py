"""Actual proof/extractor seam tests with strong refusal controls.

FixtureMap forbids global iteration; optional pinned HKB Ultimate test uses
its unmodified Map/read API from a local authorized source. No native ticks.
"""
from dataclasses import replace
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import struct
import sys
import unittest

from .extraction import GraphRequest, ExtractionBudget, extract_view
from .proofs import Query, Rule, reason
from .goa_native import (ObservedLane, NativeBinding, native_page_geometry,
                         FactPin, LANE_BYTES)
from .goa_native_bridge import request_from_reason, ReasonViewOwner
from .test_extraction import FixtureMap, Role, Fact

OWNER = "owner"
CONTEXT = "ctx"
CUE = (1., -0., -.2) + (0.,)*61
E_BUDGET = ExtractionBudget(max_lookups=32, max_rows=64, max_edges=64,
                              max_nodes=32, max_role_checks=64)
P_BUDGET = 1024


def world_fixture(Map=FixtureMap, RoleType=Role, FactType=Fact, *, extra=(), with_head=True):
    roles = tuple(RoleType(*args) for args in (
        ("p", "A", "B"), ("q", "B", "C"), ("h", "A", "C"),
        ("g", "A", "G"), ("multi", "A", "B", False)))
    facts = tuple(FactType(*args) for args in (
        ("p0", CONTEXT, "a", "p", "b", "source-p0"),
        ("p1", CONTEXT, "a", "p", "b", "source-p1"),
        ("q0", CONTEXT, "b", "q", "c", "source-q"),
        ("g0", CONTEXT, "a", "g", "g", "source-g"),
        ("m0", CONTEXT, "a", "multi", "b", "source-m0"),
        ("m1", CONTEXT, "a", "multi", "b2", "source-m1"),
        *((("h0", CONTEXT, "a", "h", "c", "source-head"),) if with_head else ()),
    ))
    entities = {"a":"A", "b":"B", "b2":"B", "c":"C", "c2":"C", "g":"G"}
    return Map(entities, roles, facts + tuple(extra))


def extraction(world, roles=("p","q","h","g","multi"), depth=2):
    request = GraphRequest(OWNER,world.version,CONTEXT,roles,depth,subjects=("a",),
                           expected_scope_version=world.scope_versions[CONTEXT])
    return extract_view(world,request,E_BUDGET,owner=OWNER)


def proof(world, view, query, rules=(), *, force=False):
    return reason(view,query,rules,current_owner=OWNER,current_generation=world.version,
        current_scope_version=world.scope_versions[CONTEXT],budget=P_BUDGET,
        current_law_versions=world.scope_versions,force_rules=force)


class GeometryFixture:
    def __init__(self):
        self.calls = []

    def __call__(self,fact):
        self.calls.append(fact.id)
        raw = struct.pack("<64f", *([.125]+[0.]*62+[-0.]))
        return (ObservedLane(fact, "page-"+fact.id, 0, sha256(raw).hexdigest(),
                            "observed-event",0,"relation",0,.1,raw),)


def owner(world_provider, view, result, geometry, rules=(), *, qualify=None, force=False):
    return ReasonViewOwner(owner=OWNER,get_map=world_provider,view=view,result=result,
        cue64=CUE,operator="typed-chain",uncertainty=.1,rules=rules,
        extraction_budget=E_BUDGET,reason_budget=P_BUDGET,
        resolve_lanes=geometry,qualify_law=qualify,force_rules=force)


class HandoffBridge(unittest.TestCase):
    def test_direct_fact_two_source_receipts_real_reason_view(self):
        w = world_fixture();v = extraction(w)
        p = proof(w,v,Query("a","p","b"))
        self.assertEqual(p.status,"fact")
        g = GeometryFixture();o = owner(lambda:w,v,p,g)
        r = o.readout();result = r.issue(o.request)
        self.assertEqual(tuple(x.fact.id for x in result.lanes),("p0","p1"))
        self.assertEqual(tuple(x.fact.source for x in result.lanes),("source-p0","source-p1"))
        self.assertEqual(result.request.proof_key,p.certificate)
        self.assertEqual(result.nbytes,2*LANE_BYTES)
        r.consume(result)
        self.assertEqual(g.calls,["p0","p1"]*2)
        self.assertFalse(result.execution_permitted)

    def test_order_and_guard_derived_needs_independent_law_authority(self):
        w=world_fixture(with_head=False);v=extraction(w)
        rules=(Rule("pq-h","h",("p","q"),("g","g")),)
        p=proof(w,v,Query("a","h","c"),rules)
        self.assertEqual(p.status,"derived")
        g=GeometryFixture();o=owner(lambda:w,v,p,g,rules)
        with self.assertRaisesRegex(ValueError,"unverified/conflicting"):
            o.readout().issue(o.request)
        self.assertEqual(g.calls,[])
        checked=[]
        def local_qualification(world,result,rule):
            # Synthetic fixture authority; not qualification of an actual law.
            checked.append(rule.id)
            return world is w and result is p and rule is rules[0]
        o=owner(lambda:w,v,p,g,rules,qualify=local_qualification)
        r=o.readout();ticket=r.issue(o.request)
        self.assertEqual(tuple(f.id for f in o.request.guards),("g0",))
        self.assertEqual(tuple(f.id for f in o.request.support),("p0","p1","q0"))
        self.assertEqual(tuple(l.fact.id for l in ticket.lanes),("p0","p1","q0"))
        r.consume(ticket)
        self.assertEqual(checked,["pq-h"]*2)
        self.assertNotIn("g0",g.calls)

    def test_forged_source_and_declared_status(self):
        w=world_fixture();v=extraction(w)
        p=proof(w,v,Query("a","p","b")); witness,=p.witnesses; hop,=witness.hops
        receipt=replace(hop.receipts[0],source="wrong-source")
        fake=replace(p,witnesses=(replace(witness,hops=(replace(hop,receipts=(receipt,)),)),))
        with self.assertRaisesRegex(ValueError,"wrong-hop"):
            request_from_reason(v,fake,cue64=CUE,operator="typed",uncertainty=.1)
        fake=replace(p,reason="fabricated_reason")
        o=owner(lambda:w,v,fake,GeometryFixture())
        with self.assertRaisesRegex(ValueError,"unverified/conflicting"):
            o.readout().issue(o.request)

    def test_forged_incomplete_slot_and_ambiguous_endpoint(self):
        w=world_fixture();v=extraction(w)
        p=proof(w,v,Query("a","multi"))
        self.assertEqual(p.status,"fact");self.assertEqual(len(p.witnesses),2)
        with self.assertRaisesRegex(ValueError,"unambiguous"):
            request_from_reason(v,p,cue64=CUE,operator="typed",uncertainty=.1)
        p=proof(w,v,Query("a","p","b"))
        for fake in (replace(p,complete=False),replace(p,execution_permitted=True)):
            with self.assertRaises(ValueError):
                request_from_reason(v,fake,cue64=CUE,operator="typed",uncertainty=.1)

    def test_conflict_after_issue_without_generation_change_still_refused(self):
        w=world_fixture();v=extraction(w)
        p=proof(w,v,Query("a","h","c"));o=owner(lambda:w,v,p,GeometryFixture())
        r=o.readout();ticket=r.issue(o.request)
        # Adversarial broken owner: hides revision from the generation pin.
        # Current slot closure must still catch the conflicting alternative.
        conflict=Fact("h1",CONTEXT,"a","h","c2","source-conflict")
        w.records[conflict.key]=conflict
        key=(CONTEXT,"a","h")
        w.index[key]=w.index[key]+(conflict,)
        with self.assertRaisesRegex(ValueError,"unverified/conflicting"):
            r.consume(ticket)

    def test_hypothesis_preserves_status_and_trace_but_no_lanes(self):
        w=world_fixture(with_head=False);v=extraction(w,roles=("p","q"))
        rules=(Rule("pq-h","h",("p","q")),)
        p=proof(w,v,Query("a","h","c"),rules)
        self.assertEqual(p.status,"hypothesis")
        g=GeometryFixture();o=owner(lambda:w,v,p,g,rules)
        r=o.readout();ticket=r.issue(o.request);r.consume(ticket)
        self.assertEqual(ticket.request.status,"hypothesis")
        self.assertEqual(ticket.request.proof_key,"")
        self.assertEqual(ticket.request.trace_key,p.certificate)
        self.assertEqual(ticket.lanes,());self.assertEqual(g.calls,[])


class PinnedHKBAndNative(unittest.TestCase):
    def test_real_hkb_supported_law_actual_readout_geometry_and_revision(self):
        source=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not source or not Path(source).is_file():
            self.skipTest("set GOA_HKB_ULTIMATE_CORE to pinned a262b357b/hkb/core.py")
        name="goa_native_hkb_ultimate_fixture"
        spec=importlib.util.spec_from_file_location(name,source)
        hkb=importlib.util.module_from_spec(spec);sys.modules[name]=hkb
        spec.loader.exec_module(hkb)
        import numpy as np
        from ziwago.memory.native_knowledge_core import NativeKnowledgeCore, Layout, HarmonicCode, Event
        from ziwago.memory.native_knowledge_port import lanes
        # Actual HKB Map fixture and independent supported-law check. Law is
        # deliberately declared, not learned by this test. Source groups are
        # separate; no claim of generalization or physical readout.
        w=world_fixture(hkb.Map,hkb.Role,hkb.Fact);holder=[w]
        v=extraction(w)
        law=hkb.Law("pq-h",("p","q"),"h",("g","g"),("fit-source",))
        rules=(Rule.from_hkb(w,law,"a"),)
        p=proof(w,v,Query("a","h","c"),rules,force=True)
        self.assertEqual(p.status,"derived")
        def qualify(world,result,rule):
            answer=hkb.read(world,(law,),CONTEXT,result.query.subject)
            return (rule == Rule.from_hkb(world,law,result.query.subject) and
                    answer.status=="supported" and answer.values==("c",))
        self.assertTrue(qualify(w,p,rules[0]))
        # Controlled identity binding from each actual premise fact to a page
        # owned by stock NativeKnowledgeCore. Events are *synthetic fixture
        # values*, not physiological observations. No production join exists.
        core=NativeKnowledgeCore(1,Layout(),capacity=4)
        rng=np.random.default_rng(42);bindings={};reference={}
        request=request_from_reason(v,p,cue64=CUE,operator="typed-chain",uncertainty=.1)
        for i,f in enumerate(request.support):
            code=HarmonicCode.from_fields(core.layout,tuple(rng.normal(size=n) for n in core.layout.roles))
            a=core.plan(code,(1.,),(0.,),(0.,)*4,1)
            self.assertTrue(core.acquire("page-"+f.id,code,a,Event(code.fingerprint,i+1,0,1,1,.9,True)))
            page=next(x for x in core.pages if x.key=="page-"+f.id)
            reference[f.id]=next(x for x in lanes(page.layout,page.payload,page.key,.1) if x.kind=="relation")
            bindings[f.id]=NativeBinding(f,page.key,page.revision,page.fingerprint,page.event,page.zone,(("relation",0),),.1)
        bank_sha=core.fingerprint();map_sha=w.version
        def resolve(f):
            binding=bindings.get(f.id)
            if binding is None:return ()
            page=next(x for x in core.pages if x.key==binding.page_key)
            return native_page_geometry(binding,page)
        o=owner(lambda:holder[0],v,p,resolve,rules,qualify=qualify,force=True)
        adapter=o.readout();ticket=adapter.issue(o.request)
        self.assertEqual(tuple(x.fact.id for x in ticket.lanes),("p0","p1","q0"))
        self.assertTrue(all(x.values64==reference[x.fact.id].values.astype('<f4').tobytes() for x in ticket.lanes))
        plan=adapter.consume_native(ticket)
        self.assertEqual(tuple(e.pin.fact.id for e in plan.entries),("p0","p1","q0"))
        self.assertTrue(all(e.lane.values.tobytes()==reference[e.pin.fact.id].values.tobytes() for e in plan.entries))
        self.assertFalse(plan.execution_permitted)
        self.assertEqual(core.fingerprint(),bank_sha);self.assertEqual(w.version,map_sha)
        self.assertFalse(ticket.execution_permitted)
        # Change only actual HKB source observation identity; old view and
        # current source binding must refuse, though physical bank unchanged.
        old=w.records["p0"]
        ticket=adapter.issue(o.request)
        holder[0]=w.revise(retract=(old.key,),add=(replace(old,source="new-source"),))
        self.assertNotEqual(holder[0].version,map_sha)
        with self.assertRaisesRegex(ValueError,"foreign/stale"):
            adapter.consume(ticket)
        self.assertEqual(core.fingerprint(),bank_sha)

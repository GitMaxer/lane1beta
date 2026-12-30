#!/usr/bin/env python3
"""Independent exact-source adapter controls."""
import unittest
import numpy as np
from knowledge_core import KnowledgeCore,Evidence,Cue
from tools.probes.frontier_role_space import Calibration
from witness_fabric import WitnessEvent
from indexed_core import IndexedKnowledge
from benchmark import row,cue
class Tests(unittest.TestCase):
    def setUp(self):
        self.o=KnowledgeCore();r=np.random.default_rng(3581);x=r.normal(size=64)
        self.o.add_anchor("a",x);self.o.add_anchor("alias",x)
        for i in ("b","c","x","y","z","red","blue"):self.o.add_anchor(i,r.normal(size=64))
        self.a=IndexedKnowledge(self.o,delta_cap=4)
    def same(self,scope,c,target="object",**kw):
        x=self.o.query(scope,c,target,**kw);y=self.a.query(scope,c,target,**kw);self.assertEqual(x,y);return x
    def q(self,scope,aa,at=None,key="q"):
        key=scope+":"+key
        x=(cue(self.o,scope,"agent",aa,key),)
        return x if at is None else x+(cue(self.o,scope,"attribute",at,key),)
    def test_exact_status_and_alignment(self):
        row(self.o,"A","e0",("a","red","x"));row(self.o,"A","e1",("a","blue","y"))
        self.assertEqual(self.same("A",self.q("A","a")).status,"ambiguous")
        r=np.random.default_rng(1);m=Calibration.fit(r.normal(size=(8,64)),r.normal(size=(8,64)))
        a=self.same("A",self.q("A","a","red"),alignment=m)
        self.assertEqual(a.identity,"x");self.assertFalse(a.execution_permitted)
        c=self.same("A",(Cue("agent","a",(("no","g0"),("no2","g1")),"no"),))
        self.assertEqual(c.status,"candidate_only");self.assertIsNone(c.identity)
    def test_cross_witness_join_is_not_a_row(self):
        row(self.o,"A","e",("a","red","x"))
        old=self.o.witnesses.latest["A","e","w0"]
        self.a.observe(Evidence("A","conflict","e","w0",old.group,old.rev,"replace",tuple(zip(self.o.roles,("b","blue","y")))))
        # Both separate witness postings match, but no whole observed variant does.
        self.assertEqual(self.same("A",self.q("A","a","blue","cross")).status,"unknown")
        self.assertEqual(self.same("A",self.q("A","a","red","actual")).status,"conflict")
    def test_weak_negative_and_conflict(self):
        row(self.o,"A","e",("a","red","x"));row(self.o,"A","weak",("a","red","y"),groups=("same","same"))
        self.assertEqual(self.same("A",self.q("A","a","red")).status,"insufficient_evidence")
        row(self.o,"B","neg",("b","red","x"),polarity=-1)
        self.assertEqual(self.same("B",self.q("B","b","red")).status,"observed_negative")
        row(self.o,"B","pos",("b","red","x"))
        self.assertEqual(self.same("B",self.q("B","b","red")).status,"conflict")
    def test_dirty_revision_duplicate_and_compact(self):
        row(self.o,"A","e",("a","red","x"));q=self.q("A","a","red");self.same("A",q)
        s=self.a.scopes["A"];before=s.base_sha;epoch=self.o.epochs["A"]
        old=self.o.witnesses.latest["A","e","w0"]
        e=Evidence("A","rep","e","w0",old.group,old.rev,"replace",tuple(zip(self.o.roles,("a","red","y"))))
        self.a.observe(e);self.assertEqual(self.same("A",q).status,"conflict")
        self.assertEqual(s.base_sha,before);self.assertEqual(s.epoch,epoch+1)
        self.a.observe(e);self.assertEqual(s.epoch,epoch+1)
        with self.assertRaises(ValueError):self.a.observe(Evidence("A","stale","e","w0",old.group,old.rev,"replace",e.roles))
        self.assertEqual(s.epoch,epoch+1)
        r=self.same("A",q);self.a.compact("A");self.assertEqual(self.same("A",q),r)
    def test_new_anchor_snapshot_and_external_epoch(self):
        row(self.o,"A","e",("a","red","x"));self.same("A",self.q("A","a","red"))
        s=self.a.scopes["A"]
        self.o.add_anchor("new",np.ones(64));q=self.q("A","new",key="new")
        a=self.same("A",q);self.assertEqual(a.status,"unknown");self.assertFalse(a.candidates)
        row(self.o,"A","newrow",("new","red","y")) # legitimate direct owner observe, epoch mismatch
        b=self.same("A",q);self.assertEqual(b.identity,"y");self.assertIsNot(s,self.a.scopes["A"])
    def test_alias_exact_role_and_observed_path(self):
        row(self.o,"A","e",("a","red","x"));row(self.o,"A","f",("alias","red","y"))
        self.assertTrue(np.array_equal(self.o.anchors.code("a"),self.o.anchors.code("alias")))
        self.assertEqual(self.same("A",self.q("A","a","red")).identity,"x")
        self.assertEqual(self.same("A",self.q("A","alias","red","alias")).identity,"y")
        row(self.o,"P","one",("a","red","b"));row(self.o,"Q","two",("b","blue","z"))
        c=cue(self.o,"P","agent","a","path")
        hops=(("P","agent","object"),("Q","agent","object"))
        r=self.o.observed_path(c,hops);self.assertEqual(self.a.observed_path(c,hops),r);self.assertEqual(r.identity,"z")
        self.assertFalse(r.execution_permitted)
    def test_unscoped_ledger_mutation_refused(self):
        row(self.o,"A","e",("a","red","x"));q=self.q("A","a","red");self.same("A",q)
        # This is deliberately outside KnowledgeCore's public observation contract.
        old=self.o.witnesses.latest["A","e","w0"]
        self.o.witnesses.apply(WitnessEvent("A","direct","e","w0",old.group,old.rev,"retract"))
        before=len(self.o.witnesses.events)
        with self.assertRaises(RuntimeError):self.a.query("A",q,"object")
        self.assertEqual(len(self.o.witnesses.events),before)
    def test_invalid_rejection_does_not_create_scope(self):
        before=dict(self.o.epochs)
        with self.assertRaises(ValueError):self.a.observe(Evidence("","e","o","w","g",-1,"append",()))
        self.assertEqual(dict(self.o.epochs),before)
    def test_exact_scalar_ties_and_repeated_role(self):
        v=np.zeros(64);v[0]=1;w=np.zeros(64);w[1]=1
        self.o.add_anchor("e0",v);self.o.add_anchor("e1",w);self.o.add_anchor("e2",w)
        row(self.o,"A","z-tail",("e1","red","e1"))
        row(self.o,"A","a-head",("e2","red","e2"))
        r=self.same("A",(Cue("agent","e0",(),"none"),))
        self.assertEqual(r.candidates,(("a-head",0.0),("z-tail",0.0)))
        self.assertIsNone(r.identity)
if __name__=="__main__":unittest.main()

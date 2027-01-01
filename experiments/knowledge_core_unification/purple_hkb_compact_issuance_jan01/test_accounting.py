import unittest
from dataclasses import replace
from unittest.mock import patch
from ..hkb.bound_world import world,report
from ..hkb.body import KnowledgeBody,_id
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_delta_issuance_jan01.issuance import Gate as Old,Write
from ..purple_hkb_delta_issuance_jan01 import directory as od
from .issuance import Gate as New
from .incidence import compact_inventory
from . import directory as nd
from .accounting import sizes,wire

class Tests(unittest.TestCase):
    def setUp(self):
        self.w=world(269401,32)
    def test_packed_root_and_path_sharing(self):
        w=self.w;old=Old(HybridMemory.acquire(w.body,("sense",),seed=269401),w.body)
        v=world(269401,32);new=New(HybridMemory.acquire(v.body,("sense",),seed=269401),v.body)
        root=new.issued.root
        self.assertEqual(od.seal(old.issued.root),nd.seal(root))
        self.assertEqual(od.records(old.issued.root),nd.records(root))
        self.assertLess(sizes(new)["additional"],sizes(old)["additional"])
        self.assertLess(wire(new)["additional"],wire(old)["additional"])
        self.assertFalse(hasattr(new.incidence,"postings"))
        self.assertFalse(hasattr(new.incidence,"events"))
        ops=[Write(report("obs-held-1",g,"held-1",w.states["held-2"],revision=1),0) for g in ("red","blue")]
        for gate in (old,new):
            d=gate.commit(gate.prepare(gate.issued,ops));gate.issue(gate.issued.memory.refresh(),d)
        self.assertEqual(od.seal(old.issued.root),nd.seal(new.issued.root))
        def ids(node):
            return set() if node is None else {id(node)}|ids(node.left)|ids(node.right)
        self.assertGreater(len(ids(root)&ids(new.issued.root)),len(ids(root))//2)
    def test_extra_posting(self):
        o=self.w.body;k=next(iter(o._postings))
        o._postings[k]["foreign-event"]=1
        with self.assertRaisesRegex(ValueError,"incomplete source incidence"):
            compact_inventory(o)
    def test_displaced_chart_member(self):
        o=self.w.body;k=next(iter(o._members));sid=next(iter(o._members[k]))
        o._members[k].remove(sid);o._members[k].add("foreign-source")
        with self.assertRaisesRegex(ValueError,"incomplete source membership"):
            compact_inventory(o)
    def test_event_duplicate_witness(self):
        o=self.w.body;e=next(k for k in o._atlas._index if k[0]=="event")
        o._atlas._index[e]=o._atlas._index[e]+o._atlas._index[e][:1]
        with self.assertRaisesRegex(ValueError,"incomplete Atlas event witness inventory"):
            compact_inventory(o)
    def test_accidental_compact_event_index_omission_refused(self):
        w=self.w;g=New(HybridMemory.acquire(w.body,("sense",),seed=269401),w.body)
        old=g.issued
        e=_id("lab","obs-held-1");original=g.incidence.sources[e]
        g.incidence.sources[e]=original[:1]
        source=Write(report("obs-held-1","red","held-1",w.states["held-2"],revision=1),0)
        with self.assertRaisesRegex(ValueError,"incomplete Atlas event witness inventory"):
            g.commit(g.prepare(old,[source]))
        self.assertIs(g.issued,old);self.assertTrue(old.current())
        g.incidence.sources[e]=original
        d=g.commit(g.prepare(old,[source]));self.assertTrue(g.issue(old.memory.refresh(),d).current())
    def test_legitimate_source_update_but_wrong_touched_posting_refused(self):
        w=self.w;g=New(HybridMemory.acquire(w.body,("sense",),seed=269401),w.body)
        old=g.issued
        source=Write(report("obs-held-1","red","held-1",w.states["held-2"],revision=1),0)
        real=KnowledgeBody._touch
        def faulty(owner,row,delta):
            real(owner,row,delta)
            if delta==1:
                k=next(owner._keys(row));owner._postings[k][_id(row.scope,row.event)]+=1
        plan=g.prepare(old,[source])
        with patch.object(KnowledgeBody,"_touch",faulty):
            with self.assertRaisesRegex(ValueError,"changed source incidence disagreement"):g.commit(plan)
        self.assertTrue(old.current());self.assertIs(g.issued,old)
    def test_legitimate_source_update_but_wrong_chart_membership_refused(self):
        w=self.w;g=New(HybridMemory.acquire(w.body,("sense",),seed=269401),w.body)
        old=g.issued
        source=Write(report("obs-held-1","red","held-1",w.states["held-2"],revision=1),0)
        real=KnowledgeBody._touch
        def faulty(owner,row,delta):
            real(owner,row,delta)
            if delta==1:owner._members[row.chart_key].add("foreign-source")
        with patch.object(KnowledgeBody,"_touch",faulty):
            with self.assertRaisesRegex(ValueError,"changed chart membership disagreement"):g.commit(g.prepare(old,[source]))
        self.assertTrue(old.current());self.assertIs(g.issued,old)
if __name__=="__main__":unittest.main()

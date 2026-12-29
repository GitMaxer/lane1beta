"""Actual owner/ledger tests for source-only lineage check."""
from dataclasses import replace
import unittest
import asyncio
import threading
from unittest.mock import patch
import numpy as np
from knowledge_core import KnowledgeCore,Evidence
from indexed_core import IndexedKnowledge
from lineage import LineageReader
from lineage_refs import SourceRefLineageReader,check_refs,SourceReview

class RefTests(unittest.TestCase):
    indexed=False
    def setUp(self):
        self.owner=KnowledgeCore()
        for i,k in enumerate(("a","b","c")):self.owner.add_anchor(k,np.eye(64)[i])
        self.backend=IndexedKnowledge(self.owner) if self.indexed else self.owner
        self.reader=SourceRefLineageReader(self.backend)
    def event(self,eid,*,scope="s",group=None,subject=None):
        return Evidence(scope,eid,subject or eid,eid,group or eid,-1,"append",
                        tuple(zip(self.owner.roles,("a","b","c"))))
    def add(self,eid,*,origins=(),parents=(),**kwargs):
        return self.reader.observe(self.event(eid,**kwargs),origins=origins,parents=parents)
    def check(self,refs,strict=False):
        return self.reader.check_refs("s",refs,require_resilient=strict)
    def test_exact_disjoint_and_no_query(self):
        a,b,c=(self.add(k,origins=(k,)) for k in ("x","y","z"))
        events=dict(self.owner.witnesses.events)
        epochs=dict(self.owner.epochs)
        original=self.backend.query
        self.backend.query=lambda *args,**kw:(_ for _ in ()).throw(AssertionError("query must not run"))
        try:
            self.assertEqual(self.check((a,b)),SourceReview("fragile",("x","y")))
            self.assertEqual(self.check((a,b),True),SourceReview("resilience_failed",("x","y")))
            self.assertEqual(self.check((a,b,c),True),SourceReview("resilient"))
        finally:self.backend.query=original
        self.assertEqual(dict(self.owner.witnesses.events),events)
        self.assertEqual(dict(self.owner.epochs),epochs)
        self.assertFalse(hasattr(self.check((a,b)),"answer"))
    def test_reject_all_bad_refs(self):
        a=self.add("a",origins=("one",));b=self.add("b",origins=("two",))
        c=self.add("c",parents=(a,));d=self.add("d",scope="other",origins=("three",))
        missing=self.backend.observe(self.event("missing"))
        same_group=self.add("g",group=a.group,origins=("other",))
        self.assertEqual(self.check((a,a)).status,"duplicate_ref")
        self.assertEqual(self.check((a,replace(b))).status,"foreign_ref")
        self.assertEqual(self.check((a,d)).status,"foreign_ref")
        self.assertEqual(self.check((a,b,missing)).status,"missing_origins")
        self.assertEqual(self.check((a,b,c)).status,"dependent")
        self.assertEqual(self.check((a,b,same_group)).status,"dependent")
        self.assertEqual(self.check((a,)).status,"proof_limit")
        self.assertEqual(self.check((a,"b")).status,"invalid_ref")
        self.assertEqual(self.check((a,)*65).status,"proof_limit")
    def test_current_revocation_and_exact_ledger(self):
        e=self.event("r");a=self.reader.observe(e,origins=("A",))
        child=self.add("c",parents=(a,));b=self.add("b",origins=("B",))
        self.assertEqual(self.check((child,b)).status,"fragile")
        self.reader.observe(replace(e,operation="replace",expected=0,event_id="rev"),origins=("A",))
        if self.indexed:self.backend.compact("s")
        self.assertEqual(self.check((a,b)).status,"stale_ref")
        self.assertEqual(self.check((child,b)).status,"stale_parent")
        self.owner.witnesses=KnowledgeCore().witnesses
        with self.assertRaises(RuntimeError):self.check((a,b))
    def test_lease_context_and_close(self):
        a,b=(self.add(k,origins=(k,)) for k in ("x","y"))
        with self.assertRaises(TypeError):check_refs(LineageReader(self.backend),"s",(a,b))
        with self.assertRaises(TypeError):check_refs(self.reader,"s",(a,b),require_resilient=1)
        with self.assertRaises(RuntimeError):self.reader.query("s",(),"object")
        errors=[]
        def foreign():
            for f in (lambda:self.check((a,b)),self.reader.close):
                try:f()
                except RuntimeError as err:errors.append(str(err))
        thread=threading.Thread(target=foreign);thread.start();thread.join()
        self.assertEqual(errors,["foreign source lease context"]*2)
        with patch("lineage_refs.os.getpid",return_value=-1):
            with self.assertRaises(RuntimeError):self.check((a,b))
        self.assertEqual(self.check((a,b)).status,"fragile")
        self.reader.close()
        self.reader.close()
        with self.assertRaises(RuntimeError):self.check((a,b))
        with self.assertRaises(RuntimeError):self.add("after",origins=("z",))

class IndexedRefTests(RefTests):
    indexed=True
    def test_index_owner_swap(self):
        a=self.add("a",origins=("a",));b=self.add("b",origins=("b",))
        self.backend.owner=KnowledgeCore()
        with self.assertRaises(RuntimeError):self.check((a,b))

class AsyncLeaseTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_task_transfer_refused(self):
        owner=KnowledgeCore()
        reader=SourceRefLineageReader(owner)
        async def foreign():
            with self.assertRaises(RuntimeError):reader.check_refs("s",())
            with self.assertRaises(RuntimeError):reader.close()
        await asyncio.create_task(foreign())
        self.assertEqual(reader.check_refs("s",()).status,"proof_limit")
        reader.close()
        with self.assertRaises(RuntimeError):reader.check_refs("s",())

if __name__=="__main__":unittest.main()

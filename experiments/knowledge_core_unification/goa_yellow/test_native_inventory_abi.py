"""Hard cap refuses unreviewed stock source/function code BEFORE own scans."""
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
from .goa_native import quote_native_inventory
from .test_nested_handoff import Harness,load
from .test_source_association import SourceHarness
from .test_native_preflight_capacity import RecursiveFixture
from .native_inventory_abi import NativeInventoryABI
import ziwago.memory.native_knowledge_core as core
import ziwago.memory.native_knowledge_coordinates as coord
import ziwago.memory.native_knowledge_port as port

class NativeInventoryABITests(unittest.TestCase):
    def setUp(self):
        self.core=load()
        if self.core is None:self.skipTest('exact HKB core required')
        self.original=core.NativeKnowledgeCore.pages.fget
        self.seen=[]
        def profile(frame,event,arg):
            if frame.f_code is self.original.__code__ and event=='return':
                self.seen.append((frame.f_locals['self'],len(arg)))
        self.profile=profile

    def _no_pages_refusal(self,call):
        old=sys.getprofile();sys.setprofile(self.profile);self.seen.clear()
        try:
            with self.assertRaisesRegex(ValueError,'hard native inventory cap'):
                call()
        finally:sys.setprofile(old)
        self.assertEqual(self.seen,[])

    def test_all_adapters_refuse_executable_drift_before_scan(self):
        h=Harness(self.core);s=SourceHarness(self.core);r=RecursiveFixture()
        calls=(
            lambda: h.issue(h.guard(max_page_references=10**6)),
            lambda: s.admit(s.adapter(max_page_references=10**6)),
            lambda: r.issue(r.guard(max_page_references=10**6)),
        )
        def extra_getter(bank):
            self.original(bank)  # would add an unquoted inventory call
            return self.original(bank)
        with patch.object(core.NativeKnowledgeCore,'pages',property(extra_getter)):
            for call in calls:
                with self.subTest(call=call):self._no_pages_refusal(call)
        # Coordinate/module call paths, not just public property identity.
        for module, name, changed in ((coord,'plan_role_read',lambda *a:None),
                                     (port,'lanes',lambda *a:()),
                                     (coord.CoordinateView,'_page',lambda *a:None)):
            with self.subTest(name=name),patch.object(module,name,changed):
                self._no_pages_refusal(calls[0])

    def test_changed_source_new_and_existing_guard_refuse(self):
        h=Harness(self.core);g=h.guard(max_page_references=10**6)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'native_knowledge_core.py'
            p.write_bytes(Path(core.__file__).read_bytes()+b'\n# source has changed\n')
            with patch.object(core,'__file__',str(p)):
                self._no_pages_refusal(lambda:h.issue(h.guard(max_page_references=10**6)))
                self._no_pages_refusal(lambda:h.issue(g))
        # A new genuine guard on unchanged stock remains supported.
        self.assertEqual(h.issue(h.guard(max_page_references=10**6)).inventory_quote.page_references_upper,475)

    def test_changed_current_code_existing_guard_and_consume(self):
        h=Harness(self.core);g=h.guard(max_page_references=10**6)
        t=h.issue(g)
        original=coord.CoordinateView._page
        with patch.object(coord.CoordinateView,'_page',lambda *a:original(*a)):
            self._no_pages_refusal(lambda:g.consume(t))
        with self.assertRaises(ValueError):g.consume(t)
        # Instance override would bypass the exact class function.
        g=h.guard(max_page_references=10**6)
        with patch.object(h.view,'_page',lambda *a:None):
            self._no_pages_refusal(lambda:h.issue(g))

    def test_callback_change_refuses_before_native_lookup(self):
        h=Harness(self.core);g=h.guard(max_page_references=10**6)
        original=g.capture
        changed=patch.object(coord.CoordinateView,'validate',lambda *a,**k:None)
        def capture():
            c=original()
            changed.start()
            return c
        g.capture=capture
        try:self._no_pages_refusal(lambda:h.issue(g))
        finally:changed.stop()

    def test_declared_capacity_requires_actual_bounded_stock_inventory(self):
        h=Harness(self.core);g=h.guard(max_page_references=10**6)
        # Cheap dict length check, no real Page acquired or modified.
        with patch.dict(h.bank._pages,{'overflow':None}):
            self._no_pages_refusal(lambda:h.issue(g))

    def test_current_executable_code_replacement_on_same_function(self):
        h=Harness(self.core)
        f=core.NativeKnowledgeCore.pages.fget
        old=f.__code__
        def replacement(bank):return ()
        try:
            f.__code__=replacement.__code__
            self._no_pages_refusal(lambda:h.issue(h.guard(max_page_references=10**6)))
        finally:f.__code__=old
        self.assertIsNotNone(h.issue(h.guard(max_page_references=10**6)).inventory_quote)

    def test_no_cap_legacy_diagnostic_and_quote_estimate_unchanged(self):
        h=Harness(self.core)
        q=quote_native_inventory('nested',len(h.env.leaves),0,h.bank.capacity)
        # No hard cap: legacy diagnostic behavior remains. It is not a
        # reviewed ABI quote and cannot be promoted to hard runtime guarantee.
        original=core.NativeKnowledgeCore.pages.fget
        with patch.object(core.NativeKnowledgeCore,'pages',property(lambda b:original(b))):
            self.assertEqual(h.issue(h.guard()).inventory_quote,q)

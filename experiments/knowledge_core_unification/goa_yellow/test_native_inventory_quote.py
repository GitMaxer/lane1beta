"""Instrument actual pinned stock getter/role plan on detached fixtures.
No physical event claimed, no new training or runtime writes.
"""
from dataclasses import replace
import sys
import unittest
from .goa_native import quote_native_inventory
from .test_native_preflight_capacity import RecursiveFixture
from .test_nested_handoff import Harness,load
from .test_source_association import SourceHarness
from .selected_acquisition_lane import SelectedAcquisition,SelectedLane
from .live_cut_guard import FIXTURE
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore

def selected(b,row,page,e,observed_receipt):
    # Explicit fixture capture only; not a genuine physical receipt.
    lane=SelectedLane(e.tick,e.zone,'source','object',0,'a'*64,'b'*64,'b'*64,0.,None)
    return SelectedAcquisition(FIXTURE,b.authority,b.clock,b.owner,b.bank,1,0,'c'*64,True,e.source,e,lane,('d'*64,)*3,(e.spikes,e.mesh_tags),e.energy,page.key,page.revision,page.fingerprint,page.event,observed_receipt)

class InventoryQuoteTests(unittest.TestCase):
    def setUp(self):
        self.core=load()
        if self.core is None:self.skipTest('exact HKB core required')
    def test_exact_page_materialization_counts_and_cap_edges(self):
        h=Harness(self.core);s=SourceHarness(self.core);r=RecursiveFixture()
        # Explicit synthetic selected-lane receipts on one external row, both
        # recursive rows, to verify additional actual one-page getter/receipt.
        row=s.batch.rows[0];page=next(p for p in s.x.bank.pages if p.event==row.acquisition_event.key)
        row=replace(row,selected_acquisition=selected(s.batch,row,page,row.acquisition_event,row.observed_event_receipt))
        s.batch=replace(s.batch,rows=(row,)+s.batch.rows[1:]);s.ledger[row.fact.id]=row
        rows=[]
        for rr in r.rows:
            e=rr.source.event;page=next(p for p in r.bank.pages if p.event==e.key)
            rows.append(replace(rr,selected_acquisition=selected(r.batch,rr,page,e,rr.source.observed_event_receipt)))
        r.rows=tuple(rows);r.batch=replace(r.batch,rows=r.rows)
        original=NativeKnowledgeCore.pages.fget;seen=[]
        def profile(frame,event,arg):
            if frame.f_code is original.__code__ and event=='return':
                seen.append((frame.f_locals['self'],len(arg)))
        plans=(
            ('nested',h.bank,len(h.env.leaves),0,lambda cap:h.issue(h.guard(max_page_references=cap))),
            ('external_association',s.x.bank,len(s.x.env.leaves),1,lambda cap:s.admit(s.adapter(max_page_references=cap,authenticate_selected=lambda *a:True))),
            ('recursive_association',r.bank,len(r.env.receipts),2,lambda cap:r.issue(r.guard(max_page_references=cap,authenticate_selected=lambda *a:True))))
        metrics=[]
        old=sys.getprofile();sys.setprofile(profile)
        try:
            for kind,bank,count,sel,call in plans:
                q=quote_native_inventory(kind,count,sel,bank.capacity)
                with self.assertRaisesRegex(ValueError,'page-reference materialization quote exceeds caller cap'):
                    call(q.page_references_upper-1)
                self.assertEqual(seen,[])
                result=call(q.page_references_upper)
                self.assertEqual(result.inventory_quote,q);self.assertEqual(len(seen),q.pages_getter_calls_upper)
                self.assertTrue(all(b is bank for b,n in seen))
                actual=sum(n for b,n in seen)
                self.assertLessEqual(actual,q.page_references_upper)
                metrics.append((kind,count,sel,q.bank_capacity,len(seen),actual,q.page_references_upper));seen.clear()
        finally:sys.setprofile(old)
        print('GOA_NATIVE_INVENTORY_QUOTE',metrics)
    def test_repeat_consumption_cap_is_per_pass_and_bounded_shape(self):
        h=Harness(self.core);q=quote_native_inventory('nested',len(h.env.leaves),0,h.bank.capacity)
        g=h.guard(max_page_references=q.page_references_upper);t=h.issue(g);v=g.consume(t)
        self.assertEqual(t.inventory_quote,v.inventory_quote)
        with self.assertRaises(ValueError):g.consume(t)
        for args in (('nested',0,0,1),('nested',22,0,22),('nested',1,1,1),('recursive_association',1,2,1),('external_association',1,0,4097)):
            with self.assertRaises(ValueError):quote_native_inventory(*args)
        # Sparse declared capacity bound, no actual inventory read needed.
        q=quote_native_inventory('recursive_association',2,1,100)
        self.assertEqual((q.pages_getter_calls_upper,q.page_references_upper),(41,4100))

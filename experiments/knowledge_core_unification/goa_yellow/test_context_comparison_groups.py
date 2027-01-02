import os,unittest
from dataclasses import replace
from unittest.mock import patch
from . import context_comparison_groups as module
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .context_comparison import read_context_comparison,ContextComparisonBudget,ScopeRoleConstraint
from .context_comparison_groups import ContextPairRequest,read_context_comparison_groups,read_context_requested_pairs
from .test_context_comparison import fixture,oracle_pair

def pair_map(blocks):
    return {(b.subject,b.constraint):b.pairs for b in blocks}

class TestContextGroups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def read(self,w,i,**kw):
        return read_context_comparison_groups(self.b,w,i,budget=kw.pop('budget',1000000),**kw)
    def test_exact_complete_groups_and_all_pair_reconstruction(self):
        for kind in ('heterogeneous','source_only','different','missing_conflict','unequal','agreement','uniform'):
            w,i=fixture(self.c,93002,6,6,4,kind)
            full=read_context_comparison(self.b,w,i,budget=1000000)
            a=self.read(w,i);b=self.read(w,i,expand_all=True)
            self.assertTrue(a.groups_independently_verified,(kind,a.reason));self.assertTrue(b.expansion_complete,b.reason)
            self.assertEqual(a.slots,full.slots);self.assertEqual(b.slots,full.slots);self.assertEqual(a.groups,b.groups)
            self.assertEqual(b.potential_pair_count,sum(len(x.pairs) for x in full.comparisons))
            self.assertEqual(pair_map(b.expanded_blocks),{(x.subject,x.constraint):x.pairs for x in full.comparisons if x.pairs})
            for g,cmp in zip(a.groups,full.comparisons):
                self.assertEqual((g.subject,g.constraint,g.status,g.all_requested_slots_qualified,g.all_requested_observed,g.observed_value_groups),
                                 (cmp.subject,cmp.constraint,cmp.status,cmp.all_requested_slots_qualified,cmp.all_requested_observed,cmp.observed_value_groups))
                by={ctx:cls for cls in g.classes for ctx in cls.contexts}
                for e in cmp.entries:
                    if e.status=='not_requested':self.assertIn(e.context,g.not_requested_contexts)
                    else:
                        x=by[e.context]
                        self.assertEqual((x.status,x.qualified,x.scope_current,x.values,x.selected_source_groups,x.current_source_groups),
                            (e.status,e.qualified,e.scope_current,e.values,e.selected_source_groups,e.current_source_groups))
            self.assertFalse(a.identity_inferred or a.cross_scope_truth or a.temporal_order_inferred or a.execution_permitted or a.write_permitted)
    def test_requested_direct_and_reversed_pair(self):
        w,i=fixture(self.c,93002,6,6,4)
        req=(ContextPairRequest(i.subjects[0],i.scopes[0].constraints[0],i.scopes[3].context,i.scopes[0].context),)
        a=self.read(w,i,pair_requests=req)
        b=read_context_requested_pairs(self.b,w,i,budget=1000000,pair_requests=req)
        self.assertTrue(a.expansion_complete and b.expansion_complete);self.assertEqual(a.slots,b.slots)
        self.assertEqual(a.expanded_blocks,b.expanded_blocks);self.assertFalse(b.groups)
        by={(x.context,x.subject,x.constraint):x for x in a.slots};q=req[0]
        self.assertEqual(a.expanded_blocks[0].pairs[0],oracle_pair(by[q.left_context,q.subject,q.constraint],by[q.right_context,q.subject,q.constraint]))
    def test_groups_complete_without_pair_budget(self):
        w,i=fixture(self.c,93002,6,6,8);limits=ContextComparisonBudget(max_pairs=1)
        a=self.read(w,i,limits=limits);self.assertTrue(a.groups_independently_verified);self.assertGreater(a.potential_pair_count,1)
        b=self.read(w,i,limits=limits,expand_all=True)
        self.assertTrue(b.groups_independently_verified);self.assertFalse(b.expansion_complete or b.expanded_blocks)
        self.assertEqual(a.groups,b.groups)
        req=(ContextPairRequest(i.subjects[0],i.scopes[0].constraints[0],i.scopes[0].context,i.scopes[1].context),)
        self.assertTrue(self.read(w,i,limits=limits,pair_requests=req).expansion_complete)
    def test_stale_and_not_requested_exact_groups(self):
        w,i=fixture(self.c,93002,6,6,4,'unequal')
        x=w.revise(add=(self.c.Fact('later','context-0','anchor','r0','v1','other-source'),))
        i=replace(i,generation=x.version)
        a=self.read(x,i);self.assertTrue(a.groups_independently_verified);self.assertFalse(a.complete_all_slots or a.all_requested_scope_pins_current)
        self.assertTrue(any(g.not_requested_contexts for g in a.groups))
        self.assertTrue(any(c.status=='stale_scope' for g in a.groups for c in g.classes))
        self.assertFalse(any(c.status=='missing' and 'context-0' in c.contexts for g in a.groups for c in g.classes))
    def test_unauthorized_pair_rejected(self):
        w,i=fixture(self.c,93002)
        req=(ContextPairRequest(i.subjects[0],ScopeRoleConstraint('not-authorized'),i.scopes[0].context,i.scopes[1].context),)
        with self.assertRaises(ValueError):self.read(w,i,pair_requests=req)
    def test_group_omission_and_changed_source_refused(self):
        w,i=fixture(self.c,93002);orig=module._encode
        def omit(*args):
            groups,n=orig(*args);g=groups[0];c=g.classes[0]
            modified=replace(c,contexts=c.contexts[:-1])
            return (replace(g,classes=(modified,)+g.classes[1:]),)+groups[1:],n
        with patch.object(module,'_encode',omit):r=self.read(w,i)
        self.assertEqual(r.status,'refused');self.assertFalse(r.groups_independently_verified or r.groups)
        def wrong(*args):
            groups,n=orig(*args);g=groups[0];c=g.classes[0]
            modified=replace(c,current_source_groups=('invented',))
            return (replace(g,classes=(modified,)+g.classes[1:]),)+groups[1:],n
        with patch.object(module,'_encode',wrong):r=self.read(w,i)
        self.assertEqual(r.status,'refused');self.assertFalse(r.groups)
        def omit_key(*args):
            groups,n=orig(*args);return groups[:-1],n
        with patch.object(module,'_encode',omit_key):r=self.read(w,i)
        self.assertEqual(r.status,'refused');self.assertFalse(r.groups_independently_verified)
    def test_expanded_pair_corruption_refused(self):
        w,i=fixture(self.c,93002);orig=module._pair_from_class
        def wrong(*args):
            r=orig(*args);return replace(r,status='fabricated')
        with patch.object(module,'_pair_from_class',wrong):r=self.read(w,i,expand_all=True)
        self.assertEqual(r.status,'refused');self.assertFalse(r.expansion_complete or r.groups)

    def test_expanded_pair_omission_refused(self):
        w,i=fixture(self.c,93002);orig=module._expand
        def omit(*args):
            blocks,n=orig(*args);b=blocks[0]
            return (replace(b,pairs=b.pairs[:-1]),)+blocks[1:],n-1
        with patch.object(module,'_expand',omit):r=self.read(w,i,expand_all=True)
        self.assertEqual(r.status,'refused');self.assertFalse(r.expansion_complete or r.groups)
    def test_forged_current_receipt_generation_refused(self):
        w,i=fixture(self.c,93002);orig=module._read_context_slots
        def tamper(*args,**kw):
            r=orig(*args,**kw);idx=next(j for j,x in enumerate(r.slots) if x.current_edges)
            x=r.slots[idx];edge=replace(x.current_edges[0],version='stale-generation')
            return replace(r,slots=r.slots[:idx]+(replace(x,current_edges=(edge,)+x.current_edges[1:]),)+r.slots[idx+1:])
        with patch.object(module,'_read_context_slots',tamper):r=self.read(w,i)
        self.assertEqual(r.status,'refused');self.assertFalse(r.groups_independently_verified)
    def test_budget_complete_group_not_false_pair_completion(self):
        w,i=fixture(self.c,93002,8,8,8);full=self.read(w,i,expand_all=True)
        for cap in (0,1,1000,full.slot_work,full.work_units-1):
            r=self.read(w,i,budget=cap,expand_all=True)
            self.assertLessEqual(r.work_units,cap)
            if r.expansion_complete:self.assertEqual(r.expanded_blocks,full.expanded_blocks)
            else:self.assertFalse(r.expanded_blocks)

if __name__=='__main__':unittest.main()

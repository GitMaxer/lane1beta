"""Actual HKB pinned recursive certificate/selected witness export tests."""
from dataclasses import replace
from pathlib import Path
import os,unittest,struct
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import fixture,oracle,FULL,S
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,CatalogBudget
from .recursive_reasoning import recursive_reason
from .linear_recursive import linear_recursive
from .regular_recursive import regular_recursive
from .left_regular import left_regular
from .recursive_handoff import recursive_envelope,verify_recursive_envelope,RecursiveEnvelopeBudget
from .goa_native import cue_bytes
from .proofs import Query

CUE=(1.,-0.,.125)+ (0.,)*61
CB=CatalogBudget()

def prep(core,case):
    w,q,laws=case;b=bind_hkb_read(core.read);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);return b,w,p,q,laws

def export(c,r,selected='x4',**kw):
    opts=dict(selected_object=selected,cue64=CUE,verification_budget=FULL,catalog_budget=CB)
    opts.update(kw);return recursive_envelope(*c,r,**opts)

class RecursiveHandoff(unittest.TestCase):
    def setUp(self):
        p=os.environ.get('HKB_CORE_FILE') or os.environ.get('GOA_HKB_ULTIMATE_CORE') or os.environ.get('GOA_HKB_CORE_PATH')
        if not p or not Path(p).is_file():self.skipTest('exact pinned actual HKB core required')
        self.core=load_core(p)
    def test_generic_and_all_compact_orientations(self):
        for direction,ops in (('left',(recursive_reason,linear_recursive,left_regular)),('right',(recursive_reason,linear_recursive,regular_recursive))):
            c=prep(self.core,fixture(self.core,5,[(0,1),(1,2),(2,3),(3,4)],direction=direction,extra=[('x0','edge','x1','e0')]))
            for op in ops:
                with self.subTest(direction=direction,operator=op.__name__):
                    r=op(*c,budget=FULL);e=export(c,r)
                    self.assertEqual(e.selected,'x4');self.assertEqual(e.selected_status,'conditional');self.assertFalse(e.unique_value)
                    self.assertEqual(tuple(v.object for v in e.alternatives),('x1','x2','x3','x4'))
                    self.assertEqual(e.nodes[-1].claim.object,'x4');self.assertEqual(e.nodes[-1].rank,e.selected_rank)
                    self.assertEqual(e.input64,cue_bytes(CUE));self.assertEqual(struct.pack('<d',-0.),e.input64[8:16])
                    self.assertEqual(e.proof_certificate,r.certificate);self.assertEqual(e.catalog_pin,c[2])
                    self.assertEqual(len(e.receipts),5)
                    self.assertEqual([x.fact.id for x in e.receipts],['f0','f4','f1','f2','f3'])
                    self.assertEqual([x.independence_group for x in e.receipts].count('e0'),2)
                    self.assertFalse(e.execution_permitted);self.assertFalse(e.production_association_permitted);self.assertFalse(e.write_permitted)
                    self.assertTrue(all(n.rank>max(e.nodes[i].rank for i in n.children) for n in e.nodes if n.kind=='conditional_law'))
                    self.assertEqual(len({l.fact.id for l in e.receipts}),len(e.receipts))
                    self.assertEqual(c[1].version,c[2].generation)
    def test_guard_reuse_and_alternative_selection(self):
        c=prep(self.core,fixture(self.core,5,[(0,1),(1,2),(2,3),(3,4)],direction='left',guarded=True,guards=[(0,'yes')]))
        for op in (recursive_reason,left_regular):
            r=op(*c,budget=FULL);a=export(c,r,'x4');b=export(c,r,'x1')
            self.assertFalse(a.unique_value or b.unique_value);self.assertEqual(a.alternatives,b.alternatives);self.assertNotEqual(a.seal,b.seal)
            self.assertGreater(a.selected_rank,b.selected_rank)
            self.assertTrue(any(l.guard==('g','yes') for l in a.law_uses))
            guard_receipt,=tuple(x for x in a.receipts if x.fact.predicate=='g')
            # Compact expansion may repeat the same observed guard; source
            # receipt emitted only once with all node+ordinal occurrences.
            if op is left_regular:self.assertGreater(len(guard_receipt.occurrences),1)
            guard_ids=[n.guard for n in a.nodes if n.guard is not None]
            self.assertGreater(len(guard_ids),1);self.assertTrue(all(a.nodes[i].kind=='observed' for i in guard_ids))
    def test_missing_stale_rank_tamper_and_bounds(self):
        c=prep(self.core,fixture(self.core,5,[(0,1),(1,2),(2,3),(3,4)],direction='right'))
        r=recursive_reason(*c,budget=FULL)
        for q in (None,'not-an-output',''):
            with self.assertRaises(ValueError):export(c,r,q)
        with self.assertRaises(ValueError):export(c,replace(r,complete=False))
        with self.assertRaises(ValueError):export(c,replace(r,values=r.values[:-1]),'x1')
        i=next(n.id for n in r.nodes if n.rank>0);n=r.nodes[i]
        for bad in (replace(n,rank=0),replace(n,children=(i,)*len(n.children)),replace(n,law='invented')):
            with self.assertRaises(ValueError):export(c,replace(r,nodes=r.nodes[:i]+(bad,)+r.nodes[i+1:]))
        j=next(n.id for n in r.nodes if len(n.children)>1);ordered=r.nodes[j]
        with self.assertRaises(ValueError):export(c,replace(r,nodes=r.nodes[:j]+(replace(ordered,children=ordered.children[::-1]),)+r.nodes[j+1:]))
        b,w,p,q,laws=c;new=w.revise(retract=('f0',))
        with self.assertRaises(ValueError):export((b,new,p,q,laws),r)
        with self.assertRaises(ValueError):export(c,r,verification_budget=replace(FULL,max_work_units=1))
        for op in (recursive_reason,linear_recursive,regular_recursive):
            v=op(*c,budget=FULL)
            for caps in (RecursiveEnvelopeBudget(max_nodes=1),RecursiveEnvelopeBudget(max_receipts=1),RecursiveEnvelopeBudget(max_occurrences=1),RecursiveEnvelopeBudget(max_alternatives=1),RecursiveEnvelopeBudget(max_expansion_work=1)):
                with self.assertRaises(ValueError):export(c,v,envelope_budget=caps)
            with self.assertRaises(ValueError):export(c,replace(v,values=v.values[:-1]),'x1')
    def test_observed_selected_in_mixed_set_no_native_promotion(self):
        c=prep(self.core,fixture(self.core,5,[(0,1),(1,2)],direction='right',extra=[('x0','reach','x3','external')]))
        for op in (recursive_reason,regular_recursive):
            r=op(*c,budget=FULL);e=export(c,r,'x3')
            self.assertEqual(e.selected_status,'observed');self.assertEqual(e.selected_rank,0);self.assertFalse(e.unique_value)
            self.assertEqual(len(e.nodes),1);self.assertEqual(len(e.receipts),1);self.assertFalse(e.production_association_permitted)
    def test_compact_tamper_and_right_guard(self):
        c=prep(self.core,fixture(self.core,5,[(0,1),(1,2),(2,3),(3,4)],direction='right',guarded=True,guards=[(i,'yes') for i in range(5)]))
        r=regular_recursive(*c,budget=FULL);e=export(c,r)
        self.assertTrue(any(n.guard is not None for n in e.nodes));self.assertEqual(e.selected,'x4')
        with self.assertRaises(ValueError):export(c,replace(r,tree=r.tree[:-1]))
        bad=replace(r.values[-1],rank=r.values[-1].rank+1)
        with self.assertRaises(ValueError):export(c,replace(r,values=r.values[:-1]+(bad,)))

    def test_detached_envelope_replay_does_not_authorize_tampered_payload(self):
        c=prep(self.core,fixture(self.core,5,[(0,1),(1,2),(2,3),(3,4)],direction='right'))
        r=regular_recursive(*c,budget=FULL);e=export(c,r);opts=dict(selected_object='x4',cue64=CUE,verification_budget=FULL,catalog_budget=CB)
        self.assertTrue(verify_recursive_envelope(*c,r,e,**opts))
        for bad in (replace(e,nodes=e.nodes[::-1]),replace(e,receipts=e.receipts[:-1]),replace(e,receipts=e.receipts[::-1]),replace(e,selected='x1'),replace(e,selected_rank=e.selected_rank-1),replace(e,alternatives=e.alternatives[:1]),replace(e,seal='a'*64)):
            self.assertFalse(verify_recursive_envelope(*c,r,bad,**opts))
        self.assertFalse(verify_recursive_envelope(*c,r,e,**dict(opts,selected_object='x1')))

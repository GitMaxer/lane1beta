import os
import unittest
from pathlib import Path
from .benchmark_path_extraction import load_core,make_fixture,KINDS,oracle_class,proof_class
from .path_read import read_path
from .proofs import Query


@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'requires exact external HKB Ultimate core')
class TestPathRead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_core(Path(os.environ['GOA_HKB_CORE_PATH']))

    def test_actual_hkb_fresh_families_budget_sweep(self):
        for i,k in enumerate(KINDS):
            for j in range(3):
                w,l,q,p=make_fixture(self.h,k,32101+100*i+j);before=w.version
                oracle=oracle_class(self.h.read(w,l,p.context,q.subject,budget=4096))
                for cap in (0,10,32,64,128,256,512,1024,100000):
                    r=read_path(w,owner=p.owner,context=p.context,query=q,laws=l,budget=cap,audit_laws=True)
                    self.assertLessEqual(r.work_units,cap)
                    if r.result and r.result.status in ('fact','derived'):
                        self.assertEqual(proof_class(r.result),oracle)
                        self.assertTrue(r.plan.complete)
                        self.assertTrue(r.verified_view.ok)
                        self.assertTrue(r.independent_plan)
                    self.assertFalse(r.execution_permitted);self.assertEqual(w.version,before)
                self.assertEqual(proof_class(r.result),oracle)

    def test_stale_guard_law_audit_vs_plain_fact(self):
        h=self.h
        w=h.Map({'a':'T','b':'T','yes':'T','no':'T'},(h.Role('x','T','T'),h.Role('g','T','T'),h.Role('head','T','T')),(h.Fact('old','C','a','head','b','src'),h.Fact('g','C','a','g','no','src')))
        q=Query('a','head');law=h.Law('known',('x',),'head',guard=('g','yes'),fit_versions=(('C','stale'),))
        direct=read_path(w,owner='owner',context='C',query=q,laws=(law,),budget=512)
        self.assertEqual(direct.stop,'direct_fact');self.assertIsNone(direct.plan)
        audit=read_path(w,owner='owner',context='C',query=q,laws=(law,),budget=512,audit_laws=True)
        self.assertEqual(audit.stop,'stale_law');self.assertIsNone(audit.result)
        self.assertEqual(audit.direct_stage.result.status,'fact')
        self.assertIsNone(audit.plan)
        bad=read_path(w,owner='owner',context='C',query=Query('missing','head'),laws=(),budget=512)
        self.assertEqual(bad.stop,'ill_typed_query')

    def test_nonexistent_query_object_refusal(self):
        h=self.h
        w=h.Map({'s':'A','o':'B'},(h.Role('r','A','B'),),(h.Fact('k','C','s','r','o','src'),))
        r=read_path(w,owner='owner',context='C',query=Query('s','r','undefined'),budget=50)
        self.assertEqual(r.stop,'ill_typed_query')
        self.assertEqual(r.work_units,3)

    def test_strict_verifier_rejects_omitted_live_slot(self):
        from dataclasses import replace
        from unittest.mock import patch
        from .path_extraction import extract_path_view
        from . import path_read as mod
        w,l,q,p=make_fixture(self.h,'branching',32401)
        actual=read_path(w,owner=p.owner,context=p.context,query=q,laws=l,budget=100000,audit_laws=True)
        self.assertTrue(actual.independent_plan)
        def forged(world,plan,budget,**kwargs):
            good=extract_path_view(world,plan,budget,**kwargs)
            # Remove one required observed terminal slot and its edge rows.
            v=good.view; target=next(s for s in reversed(v.slots) if s.edge_ids)
            keys=set(target.edge_ids)
            evil=replace(v,edges=tuple(e for e in v.edges if e.id not in keys),
                         slots=tuple(s for s in v.slots if s!=target))
            return replace(good,view=evil)
        with patch.object(mod,'extract_path_view',forged):
            out=mod.read_path(w,owner=p.owner,context=p.context,query=q,laws=l,budget=100000,audit_laws=True,prefer_linear=False)
        self.assertIsNone(out.result)
        self.assertFalse(out.independent_plan)
        self.assertTrue(out.stop.startswith('view_refused:'))
        diagnostic=read_path(w,owner=p.owner,context=p.context,query=q,laws=l,budget=100000,audit_laws=True,independent_plan=False)
        self.assertFalse(diagnostic.independent_plan)
        self.assertEqual(diagnostic.result.status,actual.result.status)

    def test_linear_theorem_selector_charged_and_equivalent(self):
        w,l,q,p=make_fixture(self.h,'heterogeneous',32417)
        linear=read_path(w,owner=p.owner,context=p.context,query=q,laws=l,budget=1024,audit_laws=True)
        trie=read_path(w,owner=p.owner,context=p.context,query=q,laws=l,budget=1024,audit_laws=True,prefer_linear=False)
        self.assertEqual(linear.extraction_operator,'linear')
        self.assertEqual(trie.extraction_operator,'trie')
        self.assertEqual(proof_class(linear.result),proof_class(trie.result))
        self.assertTrue(linear.independent_plan)
        self.assertGreater(linear.type_work,trie.type_work)
        self.assertLess(linear.path_work,trie.path_work)
        w,l,q,p=make_fixture(self.h,'repeated_role',32419)
        repeated=read_path(w,owner=p.owner,context=p.context,query=q,laws=l,budget=1024,audit_laws=True)
        self.assertEqual(repeated.extraction_operator,'trie')

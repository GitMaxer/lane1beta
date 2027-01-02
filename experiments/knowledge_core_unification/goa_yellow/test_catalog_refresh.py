"""Actual HKB revision refresh, declaration/role/guard and cap adversaries."""
from dataclasses import replace
import os
import pickle
import unittest

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .law_catalog import (CatalogBudget,caller_catalog_pin,issue_law_catalog,
                          nested_from_catalog,verify_selection_scan)
from .catalog_refresh import prepare_catalog_refresh,refresh_catalog_exact,RefreshPlan
from .test_law_catalog import sample


class ActualCatalogRefresh(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:raise unittest.SkipTest("use pinned actual HKB core")
        cls.c=load_core(path);cls.binding=bind_hkb_read(cls.c.read)
    def setUp(self):
        self.w,self.laws=sample(self.c,32)
        # Keep fit pins independently scoped so actual query revisions don't
        # mechanically invalidate all conditional laws.
        self.w=self.w.revise(add=(self.c.Fact("fit","fit","a","a","b","fit-source"),))
        self.laws=tuple(replace(l,fit_versions=(("fit",self.w.scope_versions["fit"]),))
                        for l in self.laws)
        self.b=CatalogBudget()
        self.pin=self.makepin(self.w,self.laws)
        self.issue=issue_law_catalog(self.binding,self.w,self.laws,self.pin,self.b)
        self.plan=prepare_catalog_refresh(self.issue.catalog,self.b).plan
        self.assertIsNotNone(self.plan)
    def makepin(self,w,laws,owner="owner",context="ctx"):
        return caller_catalog_pin(self.binding,w,laws,owner=owner,context=context)[0]
    def fresh(self,w,laws,p):
        return issue_law_catalog(self.binding,w,laws,p,self.b)
    def refresh(self,w,laws=None,p=None,budget=None):
        laws=self.laws if laws is None else laws
        p=self.makepin(w,laws) if p is None else p
        return refresh_catalog_exact(self.plan,w,laws,p,budget or self.b)
    def test_exact_revised_scope_new_world_old_receipt_rejected(self):
        w=self.w.revise(retract=("guard",),add=(self.c.Fact("new-g","ctx","a","g","f","new-source"),))
        r=self.refresh(w)
        self.assertEqual(r.status,"refreshed")
        self.assertEqual(r.declarations_checked,len(self.laws))
        self.assertEqual(r.affected_declarations_rechecked,0)
        self.assertEqual(r.stale_fit_pairs,())
        self.assertIs(r.catalog._by_head,self.issue.catalog._by_head)
        p=self.makepin(w,self.laws)
        s=r.catalog.select(w,p,"h")
        self.assertEqual(s.declarations,self.fresh(w,self.laws,p).catalog.select(w,p,"h").declarations)
        self.assertTrue(verify_selection_scan(self.binding,w,self.laws,p,s,expected_predicate="h").ok)
        self.assertEqual(r.catalog.select(self.w,self.pin,"h").status,"refused")
        self.assertEqual(self.issue.catalog.select(w,p,"h").status,"refused")
    def test_fit_versions_never_rewritten_and_reachable_stale_refuses(self):
        w=self.w.revise(retract=("fit",),add=(self.c.Fact("fit2","fit","a","a","c","fit-source"),))
        r=self.refresh(w)
        self.assertEqual(r.status,"refreshed")
        self.assertEqual(r.stale_fit_pairs,(("fit",self.w.scope_versions["fit"]),))
        self.assertEqual(r.catalog.select(w,r.catalog.pin,"h").reason,"stale_reachable_law")
        self.assertEqual(r.catalog._declarations,self.issue.catalog._declarations)
        repinned=tuple(replace(l,fit_versions=(("fit",w.scope_versions["fit"]),)) for l in self.laws)
        self.assertEqual(self.refresh(w,repinned).status,"rebuild_required")
    def test_competing_add_remove_and_forged_same_pin(self):
        w=self.w.revise(retract=("guard",))
        added=self.laws+(self.c.Law("more",("s",),"h"),)
        self.assertEqual(self.refresh(w,added).status,"rebuild_required")
        removed=tuple(l for l in self.laws if l.key!="competing")
        self.assertEqual(self.refresh(w,removed).status,"rebuild_required")
        oldpin=self.makepin(w,self.laws)
        self.assertEqual(self.refresh(w,removed,oldpin).status,"refused")
        forged=(replace(self.laws[0],sources=("fake-source",)),*self.laws[1:])
        self.assertEqual(self.refresh(w,forged,oldpin).reason,"catalog_content_mismatch")
        duplicate=(self.laws[0],*self.laws[:-1])
        self.assertEqual(self.refresh(w,duplicate,oldpin).status,"refused")
        reverse=tuple(reversed(self.laws))
        self.assertEqual(self.refresh(w,reverse,oldpin).status,"refreshed")
    def test_scope_and_owner_pin_reauthorization(self):
        w=self.w.revise(retract=("guard",))
        self.assertEqual(self.refresh(w,p=self.pin).status,"refused")
        self.assertEqual(self.refresh(w,p=self.makepin(w,self.laws,owner="other")).status,"refused")
        self.assertEqual(self.refresh(w,p=self.makepin(w,self.laws,context="fit")).status,"refused")
        self.assertFalse(self.refresh(w,p=replace(self.makepin(w,self.laws),scope_version="x")).catalog)
        with self.assertRaises(TypeError):pickle.dumps(self.plan)
        with self.assertRaises(AttributeError):self.plan._keys={}
    def test_current_role_functional_change_rechecked_then_selection_stale(self):
        c=self.c
        roles=tuple(replace(r,functional=False) if r.name=="h" else r for r in self.w.roles)
        w=c.Map(self.w.entities,roles,self.w.facts)
        r=self.refresh(w)
        self.assertEqual(r.status,"refreshed")
        self.assertEqual(r.affected_declarations_rechecked,2)
        # Schema change also changed fitted scope hash; don't auto repin.
        self.assertEqual(r.catalog.select(w,r.catalog.pin,"h").reason,"stale_reachable_law")
        self.assertEqual(self.fresh(w,self.laws,r.catalog.pin).status,"issued")
    def test_current_guard_type_and_functionality_denied(self):
        c=self.c
        roles=tuple(replace(r,functional=False) if r.name=="g" else r for r in self.w.roles)
        w=c.Map(self.w.entities,roles,self.w.facts)
        r=self.refresh(w)
        self.assertEqual(r.status,"refused")
        self.assertEqual(self.fresh(w,self.laws,self.makepin(w,self.laws)).status,"refused")
        # No observed guard value e left; entity type changed nevertheless.
        entities=dict(self.w.entities);entities["e"]="Different"
        w=c.Map(entities,self.w.roles,tuple(f for f in self.w.facts if f.obj!="e"))
        self.assertEqual(self.refresh(w).status,"refused")
        self.assertEqual(self.fresh(w,self.laws,self.makepin(w,self.laws)).status,"refused")
    def test_type_change_valid_and_invalid_path(self):
        c=self.c
        # No facts on noise roles, so Map can validly alter one role target
        # but the associated declared composed-law target no longer matches.
        roles=tuple(replace(r,target="Other") if r.name=="noise0" else r for r in self.w.roles)
        w=c.Map(self.w.entities,roles,self.w.facts)
        self.assertEqual(self.refresh(w).status,"refused")
        self.assertEqual(self.fresh(w,self.laws,self.makepin(w,self.laws)).status,"refused")
    def test_exact_caps_transactional_and_repeated_refresh(self):
        w=self.w.revise(retract=("guard",))
        p=self.makepin(w,self.laws);r=self.refresh(w,p=p)
        self.assertEqual(r.status,"refreshed")
        for cap in range(r.work_units):
            x=self.refresh(w,p=p,budget=replace(self.b,max_work_units=cap))
            self.assertLessEqual(x.work_units,cap)
            self.assertIsNone(x.catalog)
            self.assertIsNone(x.plan)
        exact=self.refresh(w,p=p,budget=replace(self.b,max_work_units=r.work_units))
        self.assertEqual(exact.status,"refreshed")
        w2=w.revise(add=(self.c.Fact("g2","ctx","a","g","f","s2"),))
        p2=self.makepin(w2,self.laws)
        new=refresh_catalog_exact(exact.plan,w2,self.laws,p2,self.b)
        self.assertEqual(new.status,"refreshed")
        self.assertIs(new.catalog._by_head,self.issue.catalog._by_head)
    def test_current_nested_guard_recomputed_not_cached(self):
        try:from .proofs import Query
        except ImportError:self.skipTest("integrated package")
        q=Query("a","h")
        old=nested_from_catalog(self.issue.catalog,self.w,self.pin,q,total_work_units=10000)
        self.assertEqual(old.status,"refused")
        w=self.w.revise(retract=("guard",),add=(self.c.Fact("new-g","ctx","a","g","f","new"),))
        r=self.refresh(w)
        new=nested_from_catalog(r.catalog,w,r.catalog.pin,q,total_work_units=10000)
        self.assertEqual(new.status,"conditional_derived")
        self.assertEqual(tuple(v.object for v in new.nested.values),("c",))
        self.assertNotEqual(old.nested.selection_digest,new.nested.selection_digest)
        self.assertNotEqual(old.nested.generation,new.nested.generation)
        self.assertFalse(new.execution_permitted)

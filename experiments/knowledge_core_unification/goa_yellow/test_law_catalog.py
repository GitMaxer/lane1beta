"""Actual HKB catalog closure and adversarial admission tests."""
from dataclasses import replace
import os
import pickle
import random
import unittest

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .law_catalog import (CatalogBudget,LawCatalog,caller_catalog_pin,issue_law_catalog,
                          select_laws_scan,verify_selection_scan,nested_from_catalog)


def sample(c,noise=0,stale=False,cycle=False):
    entities={x:"N" for x in "abcdef"}
    roles=tuple(c.Role(x,"N","N",True) for x in ("h","r","s","a","b","g","z"))
    roles+=tuple(c.Role("noise"+str(i),"N","N",True) for i in range(noise))
    facts=(c.Fact("source","ctx","a","a","b","s1"),
           c.Fact("target","ctx","b","b","c","s2"),
           c.Fact("alt","ctx","a","s","d","s3"),
           c.Fact("guard","ctx","a","g","e","s4"))
    world=c.Map(entities,roles,facts)
    pin=(("ctx",world.scope_versions["ctx"]),)
    laws=(c.Law("outer",("r",),"h",fit_versions=pin),
          c.Law("lower",("a","b"),"r",fit_versions=pin),
          c.Law("competing",("s",),"h",("g","e"),fit_versions=pin))
    laws+=tuple(c.Law("noise"+str(i),("z",),"noise"+str(i),
                      fit_versions=(("ctx","stale"),) if stale else pin) for i in range(noise))
    if cycle:
        laws+=(c.Law("cycle",("h",),"r"),)
    return world,laws


class ActualCatalog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:raise unittest.SkipTest("use pinned actual HKB core")
        cls.c=load_core(path);cls.binding=bind_hkb_read(cls.c.read)
    def setUp(self):
        self.w,self.laws=sample(self.c,8)
        self.b=CatalogBudget()
        self.pin,_=caller_catalog_pin(self.binding,self.w,self.laws,owner="owner",context="ctx")
        self.issue=issue_law_catalog(self.binding,self.w,self.laws,self.pin,self.b)
        self.assertEqual(self.issue.status,"issued")
    def select(self,predicate="h",budget=None):
        return self.issue.catalog.select(self.w,self.pin,predicate,budget or self.b)
    def verify(self,r,**kw):
        return verify_selection_scan(self.binding,self.w,self.laws,self.pin,r,
                                     expected_predicate="h",budget=kw.get("budget",self.b))
    def test_exact_complete_closure_competitors_and_nested_dependencies(self):
        r=self.select()
        self.assertEqual(r.status,"selected")
        self.assertEqual(tuple(d.key for d in r.declarations),("competing","lower","outer"))
        self.assertEqual(r.dependency_roles,("a","b","h","r","s"))
        self.assertEqual(r.dependency_depth,2)
        self.assertTrue(self.verify(r).ok)
        self.assertEqual(r.selection_digest,self.select().selection_digest)
        self.assertEqual(r.materialize(self.binding),self.select().materialize(self.binding))
        warm=issue_law_catalog(self.binding,self.w,self.laws,self.pin,indexed=False)
        self.assertEqual(warm.catalog.select(self.w,self.pin,"h").declarations,r.declarations)
        self.assertEqual(warm.work_units+warm.catalog.select(self.w,self.pin,"h").work_units,self.issue.work_units+r.work_units)
        self.assertFalse(r.execution_permitted)
    def test_omissions_extras_catalog_digest_and_order(self):
        r=self.select()
        self.assertFalse(self.verify(replace(r,declarations=r.declarations[1:])).ok)
        self.assertFalse(self.verify(replace(r,dependency_roles=r.dependency_roles[:-1])).ok)
        self.assertFalse(self.verify(replace(r,dependency_depth=1)).ok)
        self.assertFalse(self.verify(self.select("noise0")).ok)
        self.assertNotEqual(issue_law_catalog(self.binding,self.w,self.laws[:-1],self.pin).status,"issued")
        replaced=self.laws[:-1]+(self.c.Law("evil",("z",),"noise7"),)
        self.assertNotEqual(issue_law_catalog(self.binding,self.w,replaced,self.pin).status,"issued")
        reordered=tuple(reversed(self.laws))
        p,_=caller_catalog_pin(self.binding,self.w,reordered,owner="owner",context="ctx")
        self.assertEqual(p,self.pin)
        self.assertEqual(self.issue.catalog.select(self.w,p,"h").declarations,
                         select_laws_scan(self.binding,self.w,reordered,p,"h").declarations)
    def test_actual_type_and_global_duplicate_rejected(self):
        class Fake:
            pass
        with self.assertRaises(ValueError):
            caller_catalog_pin(self.binding,self.w,(Fake(),),owner="owner",context="ctx")
        dup=self.laws+(self.laws[0],)
        p,_=caller_catalog_pin(self.binding,self.w,dup,owner="owner",context="ctx")
        self.assertEqual(issue_law_catalog(self.binding,self.w,dup,p).reason,"duplicate_law_key")
        malformed=self.laws+(self.c.Law("bad",("untyped",),"r"),)
        p,_=caller_catalog_pin(self.binding,self.w,malformed,owner="owner",context="ctx")
        self.assertEqual(issue_law_catalog(self.binding,self.w,malformed,p).status,"refused")
    def test_stale_relevant_not_silently_removed_unrelated_selectable(self):
        w,laws=sample(self.c,3,stale=True)
        p,_=caller_catalog_pin(self.binding,w,laws,owner="owner",context="ctx")
        issue=issue_law_catalog(self.binding,w,laws,p)
        self.assertEqual(issue.catalog.select(w,p,"h").status,"selected")
        result=issue.catalog.select(w,p,"noise0")
        self.assertEqual(result.status,"refused")
        self.assertEqual(result.reason,"stale_reachable_law")
        self.assertEqual(result.declarations,())
        revised=w.revise(retract=("guard",))
        self.assertEqual(issue.catalog.select(revised,p,"h").reason,"foreign_catalog_snapshot")
        self.assertEqual(issue_law_catalog(self.binding,revised,laws,p).status,"refused")
    def test_related_cycle_refuses_independent_query_allowed(self):
        w,laws=sample(self.c,1,cycle=True)
        p,_=caller_catalog_pin(self.binding,w,laws,owner="owner",context="ctx")
        issue=issue_law_catalog(self.binding,w,laws,p)
        self.assertEqual(issue.catalog.select(w,p,"h").reason,"reachable_law_cycle")
        self.assertEqual(issue.catalog.select(w,p,"noise0").status,"selected")
    def test_atomic_caps_and_snapshot_handle(self):
        r=self.select()
        for cap in range(r.work_units):
            x=self.select(budget=replace(self.b,max_work_units=cap))
            self.assertLessEqual(x.work_units,cap)
            self.assertFalse(x.complete);self.assertEqual(x.declarations,())
        self.assertTrue(self.select(budget=replace(self.b,max_work_units=r.work_units)).complete)
        self.assertFalse(self.select(budget=replace(self.b,max_selected_laws=2)).complete)
        self.assertFalse(self.select(budget=replace(self.b,max_dependency_roles=4)).complete)
        self.assertFalse(self.select(budget=replace(self.b,max_dependency_depth=1)).complete)
        self.assertFalse(self.select(budget=replace(self.b,max_catalog_laws=10)).complete)
        self.assertEqual(self.issue.catalog.select(self.w,replace(self.pin,owner="new"),"h").status,"refused")
        for cap in range(self.issue.work_units):
            issue=issue_law_catalog(self.binding,self.w,self.laws,self.pin,replace(self.b,max_work_units=cap))
            self.assertIsNone(issue.catalog);self.assertLessEqual(issue.work_units,cap)
        with self.assertRaises(TypeError):pickle.dumps(self.issue.catalog)
        with self.assertRaises(ValueError):LawCatalog(self.binding,self.w,self.pin,(),{})
        with self.assertRaises(AttributeError):self.issue.catalog._by_head={}
    def test_independent_scan_exact_caps(self):
        r=self.select();v=self.verify(r)
        self.assertTrue(v.ok)
        for cap in range(v.work_units):
            x=self.verify(r,budget=replace(self.b,max_work_units=cap))
            self.assertFalse(x.ok);self.assertLessEqual(x.work_units,cap)
        self.assertTrue(self.verify(r,budget=replace(self.b,max_work_units=v.work_units)).ok)
    def test_nested_competing_active_laws_retained(self):
        try:
            from .nested_reasoning import NestedBudget
            from .proofs import Query
        except ImportError: self.skipTest("nested module in integrated package")
        q=Query("a","h")
        a=nested_from_catalog(self.issue.catalog,self.w,self.pin,q,total_work_units=10000)
        b=nested_from_catalog(None,self.w,self.pin,q,total_work_units=10000,cold_laws=self.laws,binding=self.binding)
        self.assertEqual(a.status,"refused") # independent active alternative conflict
        self.assertEqual(a.nested.conflicts,b.nested.conflicts)
        self.assertEqual(a.nested.selection_digest,a.selection.selection_digest)
        self.assertEqual(a.nested.law_digest,a.selection.law_digest)
        self.assertFalse(a.execution_permitted)
        # One omitted competing law would yield a false unique conditional answer.
        reduced=tuple(l for l in self.laws if l.key!="competing")
        self.assertNotEqual(issue_law_catalog(self.binding,self.w,reduced,self.pin).status,"issued")
        for cap in range(0,a.work_units,5):
            out=nested_from_catalog(self.issue.catalog,self.w,self.pin,q,total_work_units=cap)
            self.assertLessEqual(out.work_units,cap)
            if out.nested is not None:self.assertFalse(out.nested.values)

    def test_randomized_dependency_dags_and_guard_only_roles(self):
        for seed in range(60):
            rng=random.Random(63200+seed)
            roles=tuple(self.c.Role(f"p{i}","N","N",True) for i in range(24))
            w=self.c.Map({"a":"N","b":"N"},roles,())
            laws=[]
            for i in range(1,24):
                for j in range(rng.randrange(3)):
                    path=tuple(f"p{rng.randrange(i)}" for _ in range(rng.randint(1,4)))
                    # p23 never appears in path for head <23; guard declarations
                    # must not activate its intensional role.
                    guard=("p23","b") if i!=23 and rng.randrange(2) else None
                    laws.append(self.c.Law(f"L{i}-{j}",path,f"p{i}",guard))
            rng.shuffle(laws);laws=tuple(laws)
            p,_=caller_catalog_pin(self.binding,w,laws,owner="owner",context="ctx")
            issued=issue_law_catalog(self.binding,w,laws,p)
            self.assertEqual(issued.status,"issued")
            q=f"p{rng.randrange(1,23)}"
            # Independent whole-list fixed point, ignoring observations/guards.
            seen={q}
            while True:
                grow=seen|{dep for l in laws if l.head in seen for dep in l.path}
                if grow==seen:break
                seen=grow
            expected={l.key for l in laws if l.head in seen}
            b=replace(self.b,max_dependency_depth=32)
            x=issued.catalog.select(w,p,q,b)
            if len(expected)>b.max_selected_laws:
                self.assertFalse(x.complete);self.assertEqual(x.declarations,());continue
            self.assertTrue(x.complete)
            self.assertEqual(set(x.dependency_roles),seen)
            self.assertEqual({d.key for d in x.declarations},expected)
            self.assertNotIn("p23",seen)
            self.assertTrue(verify_selection_scan(self.binding,w,laws,p,x,expected_predicate=q,budget=b).ok)

    def test_nested_guard_grounded_on_intermediate_subject_not_root(self):
        try:
            from .proofs import Query
        except ImportError:self.skipTest("integrated package")
        c=self.c
        roles=tuple(c.Role(x,"N","N",True) for x in ("h","r","a","b","g","z"))
        w=c.Map({x:"N" for x in "abcdef"},roles,(
            c.Fact("a","ctx","a","a","b","s1"),
            c.Fact("b","ctx","b","b","c","s2"),
            c.Fact("g-root","ctx","a","g","f","s3"),
            c.Fact("g-child","ctx","b","g","e","s4"),
            c.Fact("alt-child","ctx","b","z","d","s5"),
        ))
        laws=(c.Law("outer",("a","r"),"h"),
              c.Law("inner",("b",),"r",("g","e")),
              c.Law("competitor",("z",),"r",("g","e")),
              c.Law("irrelevant_guard_intensional",("z",),"g"))
        p,_=caller_catalog_pin(self.binding,w,laws,owner="owner",context="ctx")
        issue=issue_law_catalog(self.binding,w,laws,p)
        selected=issue.catalog.select(w,p,"h")
        self.assertEqual({d.key for d in selected.declarations},{"outer","inner","competitor"})
        result=nested_from_catalog(issue.catalog,w,p,Query("a","h"),total_work_units=10000)
        self.assertEqual(result.status,"refused")
        self.assertTrue(any(x.subject=="b" and x.predicate=="r" and set(x.values)=={"c","d"}
                            for x in result.nested.conflicts))

"""Actual HKB nested AND/OR observation-budget scheduling and oracle."""
from itertools import product
from dataclasses import replace
import os
import unittest

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .proofs import Query
from .nested_source_fused import qualify_nested_sources_once
from .nested_evidence_schedule import (EvidenceTarget,schedule_nested_evidence)
from .test_nested_evidence_obligations import fixture


def oracle_schedule(planner,cap,targets=None,include_revalidation=False):
    """Independent exhaustive count-vector oracle, not union mask search."""
    if targets is None:weights={(r.object,r.mode,r.head_group):1 for r in planner.routes if r.alternatives}
    else:weights={(t.object,t.mode,t.head_group):t.utility for t in targets}
    routes={};max_counts={}
    for r in planner.routes:
        key=r.object,r.mode,r.head_group
        if key not in weights:continue
        options=[]
        for p in r.alternatives:
            if p.requires_fit_revalidation and not include_revalidation:continue
            req={(x.kind,x.proposition):x.observation_count for x in p.requirements}
            if sum(req.values())>cap:continue
            options.append(req)
            for k,v in req.items():max_counts[k]=max(max_counts.get(k,0),v)
        if options:routes[key]=options
    keys=sorted(max_counts);best=(0,0,())
    for counts in product(*(range(max_counts[k]+1) for k in keys)):
        cost=sum(counts)
        if cost>cap:continue
        selected=dict(zip(keys,counts))
        gain=sum(weights[k] for k,options in routes.items() if any(all(selected.get(x,0)>=n for x,n in p.items()) for p in options))
        ids=tuple((k,i) for k,n in zip(keys,counts) for i in range(1,n+1))
        v=(gain,cost,ids)
        if gain>best[0] or gain==best[0] and (cost<best[1] or cost==best[1] and ids<best[2]):best=v
    return best


class ActualEvidenceSchedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:raise unittest.SkipTest("use pinned actual HKB core")
        cls.c=load_core(path);cls.b=bind_hkb_read(cls.c.read)
    def args(self,w,laws):
        p=caller_catalog_pin(self.b,w,laws,owner="owner",context="scope")[0]
        cat=issue_law_catalog(self.b,w,laws,p).catalog
        return dict(binding=self.b,catalog=cat,pin=p,laws=laws)
    def schedule(self,w,laws,q,budget,cap=1000000,**kw):
        return schedule_nested_evidence(w,q,observation_budget=budget,total_work_units=cap,
                              **self.args(w,laws),**kw)
    def stable(self,w,laws):
        w=w.revise(add=(self.c.Fact("fit-row","fit","a","r","b","fit-data"),))
        return w,tuple(replace(l,fit_versions=(("fit",w.scope_versions["fit"]),)) for l in laws)
    def actual_union(self,w,laws,q,s,pair=False):
        rows=[];head_groups={};i=0
        for req in s.selected:
            for _ in range(req.observation_count):
                g=f"external-independent-{i}"
                self.assertNotIn(g,s.fresh_groups_distinct_from)
                rows.append(self.c.Fact(f"evidence-{i}","scope",req.proposition.subject,
                                      req.proposition.predicate,req.proposition.object,g))
                if req.kind!="independently_reobserve_premise":head_groups.setdefault(req.proposition.object,[]).append(g)
                i+=1
        revised=w.revise(add=tuple(rows))
        r=qualify_nested_sources_once(revised,q,total_work_units=1000000,
                           pairwise_distinct_leaves=pair,**self.args(revised,laws))
        if s.requires_external_fit_revalidation:
            self.assertFalse(r.complete_negative_diagnostics);return
        self.assertTrue(r.complete_negative_diagnostics)
        truth={(c.object,c.head_group):c.status for c in r.diagnostic.candidates}
        for covered in s.covered:
            t=covered.target
            if t.mode=="existing_head_group":self.assertEqual(truth[t.object,t.head_group],"independent_conditional")
            else:self.assertTrue(any(truth.get((t.object,g))=="independent_conditional" for g in head_groups[t.object]))
    def test_exact_components_flat_and_or_shared_prerequisites(self):
        w,laws,q=fixture(self.c,safe=False,nheads=5);w,laws=self.stable(w,laws)
        for cap in (0,1,2,3,4):
            a=self.schedule(w,laws,q,cap,method="components")
            b=self.schedule(w,laws,q,cap,method="exact_union")
            self.assertTrue(a.final_current_pin_verified and b.final_current_pin_verified)
            self.assertTrue(a.optimal and b.optimal)
            oracle=oracle_schedule(a.planner,cap)
            self.assertEqual((a.conditional_utility,a.observation_count),oracle[:2])
            self.assertEqual((b.conditional_utility,b.observation_count),oracle[:2])
            self.assertEqual(a.selected,b.selected)
            if a.selected:self.actual_union(w,laws,q,a)
    def test_pairwise_shared_multiplicity_max_not_sum(self):
        c=self.c
        w=c.Map({"a":"N"},(c.Role("h","N","N",True),c.Role("r","N","N",True)),(
            c.Fact("h1","scope","a","h","a","head1"),
            c.Fact("h2","scope","a","h","a","head2"),
            c.Fact("body","scope","a","r","a","fit"),
            c.Fact("training","fit","a","r","a","fit-data")))
        laws=(c.Law("repeat",("r","r"),"h",sources=("fit",),
                    fit_versions=(("fit",w.scope_versions["fit"]),)),);q=Query("a","h")
        a=self.schedule(w,laws,q,2,pairwise_distinct_leaves=True)
        self.assertTrue(a.optimal)
        self.assertEqual(a.conditional_utility,2)
        self.assertEqual(a.observation_count,2)
        self.assertEqual(len(a.selected),1)
        self.assertEqual(a.selected[0].observation_count,2)
        self.assertEqual({x.target.head_group for x in a.covered},{"head1","head2"})
        self.actual_union(w,laws,q,a,True)
    def test_disconnected_components_actual_nonfunctional_relation(self):
        c=self.c
        w=c.Map({x:"N" for x in "abc"},(c.Role("h","N","N",False),c.Role("r","N","N",False)),(
            c.Fact("hb","scope","a","h","b","head-b"),c.Fact("hc","scope","a","h","c","head-c"),
            c.Fact("rb","scope","a","r","b","fit"),c.Fact("rc","scope","a","r","c","fit")))
        laws=(c.Law("law",("r",),"h",sources=("fit",)),);q=Query("a","h")
        a=self.schedule(w,laws,q,2,method="components")
        b=self.schedule(w,laws,q,2,method="exact_union")
        self.assertTrue(a.optimal and b.optimal)
        self.assertEqual(a.components,2)
        self.assertEqual((a.conditional_utility,a.observation_count),oracle_schedule(a.planner,2)[:2])
        self.assertEqual(a.selected,b.selected)
        self.actual_union(w,laws,q,a)
    def test_revalidation_is_not_immediate_utility(self):
        w,laws,q=fixture(self.c,safe=False)
        a=self.schedule(w,laws,q,4)
        self.assertEqual(a.status,"revision_required")
        self.assertEqual(a.conditional_utility,0)
        self.assertTrue(a.revision_required_targets)
        self.assertEqual(a.selected,())
        b=self.schedule(w,laws,q,4,include_revalidation=True)
        self.assertTrue(b.optimal and b.requires_external_fit_revalidation)
        self.assertGreater(b.conditional_utility,0)
        self.actual_union(w,laws,q,b)
    def test_explicit_target_utility_and_greedy_feasible(self):
        w,laws,q=fixture(self.c,safe=False,nheads=5);w,laws=self.stable(w,laws)
        opts=(EvidenceTarget("d","existing_head_group","head1",7),
              EvidenceTarget("d","existing_head_group","head2",2),
              EvidenceTarget("d","new_head_observation",None,10))
        a=self.schedule(w,laws,q,2,targets=opts)
        b=self.schedule(w,laws,q,2,targets=opts,method="greedy")
        self.assertTrue(a.optimal);self.assertFalse(b.optimal)
        self.assertEqual((a.conditional_utility,a.observation_count),oracle_schedule(a.planner,2,opts)[:2])
        self.assertLessEqual(b.conditional_utility,a.conditional_utility)
        if b.selected:self.actual_union(w,laws,q,b)
        unknown=(EvidenceTarget("unknown","new_head_observation",None),)
        self.assertEqual(self.schedule(w,laws,q,3,targets=unknown).status,"refused")
    def test_exact_work_cap_and_conflict_unknown(self):
        w,laws,q=fixture(self.c,safe=False);w,laws=self.stable(w,laws)
        full=self.schedule(w,laws,q,3);self.assertTrue(full.optimal)
        for cap in range(0,full.work_units,31):
            a=self.schedule(w,laws,q,3,cap=cap)
            self.assertLessEqual(a.work_units,cap)
            self.assertFalse(a.final_current_pin_verified)
            self.assertEqual(a.selected,())
        self.assertTrue(self.schedule(w,laws,q,3,cap=full.work_units).optimal)
        w,laws,q=fixture(self.c,head_conflict=True)
        self.assertEqual(self.schedule(w,laws,q,3).status,"unqualified")
        c=self.c
        w=c.Map({"a":"N"},(c.Role("h","N","N",True),),())
        a=self.schedule(w,(),Query("a","h"),3)
        self.assertEqual(a.status,"unqualified");self.assertEqual(a.selected,())
        self.assertTrue(a.planner.questions)

    def test_exact_common_prefix_residual_split_and_empty_residual(self):
        c=self.c
        w=c.Map({x:"N" for x in "abcd"},(c.Role("h","N","N",False),
            c.Role("m","N","N",True),c.Role("r","N","N",True),c.Role("t","N","N",False)),(
            c.Fact("prefix","scope","a","r","b","fit-r"),
            c.Fact("hc","scope","a","h","c","head-c"),
            c.Fact("hd","scope","a","h","d","head-d"),
            c.Fact("tc","scope","b","t","c","safe-c"),
            c.Fact("td","scope","b","t","d","fit-t"),
            c.Fact("training","fit","a","r","b","training")))
        pins=(("fit",w.scope_versions["fit"]),)
        laws=(c.Law("outer",("m","t"),"h",sources=("fit-t",),fit_versions=pins),
              c.Law("prefix-law",("r",),"m",sources=("fit-r",),fit_versions=pins))
        q=Query("a","h")
        for cap in (0,1,2,3,4):
            a=self.schedule(w,laws,q,cap,method="factored_components")
            b=self.schedule(w,laws,q,cap,method="exact_union")
            self.assertTrue(a.optimal and b.optimal)
            self.assertEqual((a.conditional_utility,a.observation_count,a.selected),
                             (b.conditional_utility,b.observation_count,b.selected))
            self.assertEqual((a.conditional_utility,a.observation_count),oracle_schedule(a.planner,cap)[:2])
            if cap==1:
                self.assertEqual(a.conditional_utility,1)
                self.assertEqual(a.observation_count,1)
                self.assertGreater(a.mandatory_atoms_factored,0)
                self.assertEqual(a.covered[0].target.object,"c") # empty residual only after common paid
            if cap==3:self.assertGreater(a.factor_splits,0)
            if a.selected:self.actual_union(w,laws,q,a)

    def test_common_prefix_zero_no_pay_option_competing_utility(self):
        c=self.c
        # Component A needs common r prefix plus t repair (cost2).
        # Independent component B has high utility one direct v repair.
        w=c.Map({x:"N" for x in "abcde"},(c.Role("h","N","N",False),
            c.Role("m","N","N",True),c.Role("r","N","N",True),c.Role("t","N","N",False),c.Role("v","N","N",False)),(
            c.Fact("prefix","scope","a","r","b","fit-r"),
            c.Fact("hc","scope","a","h","c","head-c"),
            c.Fact("hd","scope","a","h","d","head-d"),
            c.Fact("he","scope","a","h","e","head-e"),
            c.Fact("tc","scope","b","t","c","fit-t"),
            c.Fact("td","scope","b","t","d","fit-t"),
            c.Fact("ve","scope","a","v","e","fit-v")))
        laws=(c.Law("outer",("m","t"),"h",sources=("fit-t",)),
              c.Law("prefix-law",("r",),"m",sources=("fit-r",)),
              c.Law("alternative",("v",),"h",sources=("fit-v",)))
        q=Query("a","h")
        targets=(EvidenceTarget("c","existing_head_group","head-c",1),
                 EvidenceTarget("d","existing_head_group","head-d",1),
                 EvidenceTarget("e","existing_head_group","head-e",100))
        a=self.schedule(w,laws,q,2,targets=targets,method="factored_components")
        self.assertTrue(a.optimal)
        self.assertEqual(a.conditional_utility,100)
        self.assertEqual(a.observation_count,1)
        self.assertGreater(a.mandatory_atoms_factored,0)
        self.assertEqual(a.selected[0].proposition.predicate,"v")
        self.assertEqual((a.conditional_utility,a.observation_count),oracle_schedule(a.planner,2,targets)[:2])
        self.actual_union(w,laws,q,a)

    def test_factored_strict_pairwise_prefix_atoms_and_revalidation(self):
        c=self.c
        w=c.Map({"a":"N"},(c.Role("h","N","N",True),c.Role("r","N","N",True)),(
            c.Fact("h1","scope","a","h","a","head1"),
            c.Fact("h2","scope","a","h","a","head2"),
            c.Fact("body","scope","a","r","a","fit")))
        laws=(c.Law("repeat",("r","r"),"h",sources=("fit",),
                    fit_versions=(("scope",w.scope_versions["scope"]),)),)
        q=Query("a","h")
        default=self.schedule(w,laws,q,2,pairwise_distinct_leaves=True,method="factored_components")
        self.assertEqual(default.status,"revision_required")
        self.assertEqual(default.conditional_utility,0)
        a=self.schedule(w,laws,q,2,pairwise_distinct_leaves=True,method="factored_components",include_revalidation=True)
        self.assertTrue(a.optimal and a.requires_external_fit_revalidation)
        self.assertEqual(a.conditional_utility,2)
        self.assertEqual(a.observation_count,2)
        self.assertEqual(a.mandatory_atoms_factored,2)
        self.assertEqual(a.selected[0].observation_count,2)
        self.assertEqual((a.conditional_utility,a.observation_count),oracle_schedule(a.planner,2,include_revalidation=True)[:2])
        self.actual_union(w,laws,q,a,True)

    def test_factored_exact_total_work_cap(self):
        w,laws,q=fixture(self.c,safe=False,nheads=8);w,laws=self.stable(w,laws)
        full=self.schedule(w,laws,q,4,method="factored_components")
        self.assertTrue(full.optimal)
        for cap in range(0,full.work_units,31):
            r=self.schedule(w,laws,q,4,cap=cap,method="factored_components")
            self.assertLessEqual(r.work_units,cap)
            self.assertFalse(r.final_current_pin_verified)
            self.assertEqual(r.selected,())
        self.assertTrue(self.schedule(w,laws,q,4,cap=full.work_units,method="factored_components").optimal)

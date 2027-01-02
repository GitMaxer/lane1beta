"""Objective-specific clique selection, metered witness/bound and HKB checks."""
import os
import unittest
from dataclasses import replace
from pathlib import Path

try:
    from .clique_routing import (CliqueContext,Pair,CliqueSwitch,calibrate,witness_reserve,verify_witness_metered,
        verify_root_bound_metered,verify_component_bound_metered,context_from_graph,feature_fee)
    from .benchmark_clique_routing import (load_actual,make_case,prepare,execute_solver,eligible,OBJECTIVES,run,
        operators,root_certificate,component_clique)
except ImportError:
    from clique_routing import (CliqueContext,Pair,CliqueSwitch,calibrate,witness_reserve,verify_witness_metered,
        verify_root_bound_metered,verify_component_bound_metered,context_from_graph,feature_fee)
    from benchmark_clique_routing import (load_actual,make_case,prepare,execute_solver,eligible,OBJECTIVES,run,
        operators,root_certificate,component_clique)


class UnitTests(unittest.TestCase):
    def graph(self):
        return operators.CompatibilityGraph.from_edges(("a","b","c","d","e"),(("a","b"),("b","c"),("a","c"),("d","e")),(("a","d"),))

    def test_metered_local_witness(self):
        g=self.graph()
        r=verify_witness_metered(g,("a","b","c"),witness_reserve(g.size))
        self.assertTrue(r.valid and r.complete)
        self.assertFalse(verify_witness_metered(g,("a","d"),witness_reserve(g.size)).valid)
        self.assertFalse(verify_witness_metered(g,("b","e"),witness_reserve(g.size)).valid)
        self.assertFalse(verify_witness_metered(g,("a","a"),witness_reserve(g.size)).valid)
        for cap in range(r.work):
            cut=verify_witness_metered(g,("a","b","c"),cap)
            self.assertLessEqual(cut.work,cap)
            self.assertFalse(cut.valid)

    def test_independent_root_and_component_bound(self):
        g=self.graph()
        r=root_certificate.root_certificate_max_clique(g,2048)
        witness=verify_witness_metered(g,r.search.witness,witness_reserve(g.size))
        b=verify_root_bound_metered(g,r,witness.mask,2048)
        self.assertTrue(b.valid and b.complete)
        self.assertEqual(b.upper,r.independent_upper)
        bad=replace(r,independent_upper=r.independent_upper+1)
        self.assertFalse(verify_root_bound_metered(g,bad,witness.mask,2048).valid)
        for cap in range(b.work):
            cut=verify_root_bound_metered(g,r,witness.mask,cap)
            self.assertLessEqual(cut.work,cap)
            self.assertFalse(cut.complete)
        c=component_clique.component_max_clique(g,2048)
        witness2=verify_witness_metered(g,c.search.witness,witness_reserve(g.size))
        b2=verify_component_bound_metered(g,c,witness2.mask,2048)
        self.assertTrue(b2.valid and b2.complete)
        self.assertEqual(b2.upper,c.independent_upper)
        bad2=replace(c,independent_upper=c.independent_upper+1)
        self.assertFalse(verify_component_bound_metered(g,bad2,witness2.mask,2048).valid)

    def test_features_use_only_local_graph(self):
        g=self.graph();x=context_from_graph(g,512)
        self.assertEqual(x.n,5);self.assertEqual(x.edge_twice,8);self.assertEqual(x.forbidden_twice,2)
        self.assertGreater(feature_fee(g.size),0)
        self.assertEqual(len(x.keys()),3)

    def test_group_support_and_safe_calibration(self):
        key=CliqueContext(14,32,12,1,7,0,512)
        rows=[Pair(f"fit{g}",key,"alternative",.1,.08)for g in range(3)for _ in range(3)]
        table=CliqueSwitch.fit("anchor",rows)
        self.assertTrue(table.active(False));self.assertTrue(table.active(True))
        self.assertEqual(table.choose(key,True)[0],"alternative")
        cal=[Pair(f"cal{g}",key,"alternative",.1,.08)for g in range(3)for _ in range(3)]
        self.assertEqual(calibrate(table,cal),frozenset({"alternative"}))
        cal.append(Pair("cal1",key,"alternative",-1.,-.9))
        self.assertFalse(calibrate(table,cal))
        self.assertFalse(table.filtered(frozenset()).active(True))
        bad=CliqueSwitch.fit("anchor",[Pair("one",key,"alternative",1.,.8)]*100)
        self.assertEqual(bad.supported,0);self.assertFalse(bad.active(False))


CORE=os.environ.get("GOA_HKB_CORE_PATH","")


@unittest.skipUnless(CORE and Path(CORE).is_file(),"pinned HKB U15 source not supplied")
class ActualCliqueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_actual(CORE)

    def test_all_actual_modes_under_caps(self):
        for family in ("dense_conflict","skew_components","duplicate_bridge","heterogeneous_joins","conflict_chain","isolated_noise"):
            for cap in (256,512,1024,2048,4096):
                p=prepare(make_case(self.h,104101,1,family,cap=cap))
                for objective in OBJECTIVES:
                    for mode in eligible(objective):
                        r=execute_solver(p,objective,mode)
                        self.assertFalse(r["unsafe"])
                        self.assertLessEqual(r["work"],cap)
                        self.assertEqual(r["work"],sum(r[k]for k in ("build_work","selection_work","group_work","search_work","witness_work","certificate_work")))
                        if r["independent_cert"]:self.assertEqual(r["size"],p.optimum)
                        if r["complete"]:self.assertEqual(r["size"],p.optimum)

    def test_full_cohort_objective_separation_and_offline_fee(self):
        r=run(self.h)
        self.assertEqual(r["protocol"]["held_queries"],96)
        for objective in OBJECTIVES:
            for split in ("gate_controls","held_diagnostic"):
                rows=r[split][objective]
                self.assertEqual(len({x["build_work"]for x in rows.values()}),1)
                for x in rows.values():
                    self.assertEqual(x["unsafe"],0)
                    self.assertEqual(x["cap_violations"],0)
                    self.assertEqual(x["work"],sum(x[k]for k in("build_work","selection_work","group_work","search_work","witness_work","certificate_work")))
                if not r["gate"][objective]["offline_safe_active"]:
                    self.assertEqual(rows["safe_switch"]["router_fee"],0)
                if not r["gate"][objective]["offline_mean_active"]:
                    self.assertEqual(rows["mean_switch"]["router_fee"],0)
            for x in r["scale_without_oracle"][objective].values():
                self.assertEqual(x["known_oracle_queries"],0)
                self.assertEqual(x["unsafe"],0)


if __name__=="__main__":
    unittest.main()

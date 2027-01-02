"""Actual HKB semantic recurrence with protected final live reserve."""
from dataclasses import replace
import os
import unittest

from .benchmark_extraction import load_core
from .benchmark_path_extraction import make_fixture,BASE,oracle_class,proof_class
from .hkb_direct import bind_hkb_read
from .budgeted_recurrent import recurrent_budgeted_hkb


class ActualBudgetedRecurrentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:
            raise unittest.SkipTest("set GOA_HKB_ULTIMATE_CORE to pinned a262b357b/hkb/core.py")
        cls.core=load_core(path);cls.binding=bind_hkb_read(cls.core.read)

    def test_exact_oracle_and_caps_all_modes(self):
        for kind in ("heterogeneous","homogeneous","branching","body_conflict",
                     "missing","guard_inactive","guard_conflict","head_conflict"):
            w,ls,q,p=make_fixture(self.core,kind,45001)
            expected=oracle_class(self.core.read(w,ls,"ctx",q.subject,budget=4096))
            before=w.dump()
            for mode in ("lease","ordinary","ordinary_rowcap"):
                full=recurrent_budgeted_hkb(self.binding,w,q,ls,owner=p.owner,context=p.context,
                                            budget=10000,shape=BASE,mode=mode)
                self.assertEqual(proof_class(full.result),expected,(kind,mode,full.stop))
                self.assertTrue(full.final_verified)
                for cap in (0,8,16,32,64,128,256,512):
                    r=recurrent_budgeted_hkb(self.binding,w,q,ls,owner=p.owner,context=p.context,
                                             budget=cap,shape=BASE,mode=mode)
                    self.assertLessEqual(r.work_units,cap)
                    got=proof_class(r.result)
                    self.assertTrue(got[0]=="unresolved" or got==expected,(kind,mode,cap,got))
                    if got[0]!="unresolved":
                        self.assertTrue(r.final_verified)
                    if r.result is not None:
                        self.assertEqual(r.result.view_digest,r.view.view_digest)
                self.assertEqual(w.dump(),before)

    def test_direct_observed_fact_without_laws(self):
        c=self.core
        w=c.Map({"a":"N","b":"N"},(c.Role("h","N","N"),),
                (c.Fact("fact","ctx","a","h","b","src"),))
        from .proofs import Query
        for mode in ("ordinary","lease","ordinary_rowcap"):
            r=recurrent_budgeted_hkb(self.binding,w,Query("a","h"),(),owner="owner",
                                     context="ctx",budget=256,shape=BASE,mode=mode)
            self.assertTrue(r.final_verified)
            self.assertEqual(proof_class(r.result),("positive",("b",)))

    def test_stale_fit_pin_refuses_before_issue(self):
        w,ls,q,p=make_fixture(self.core,"homogeneous",45002)
        ls=(replace(ls[0],fit_versions=(("ctx","old"),)),)
        for mode in ("ordinary","lease","ordinary_rowcap"):
            r=recurrent_budgeted_hkb(self.binding,w,q,ls,owner=p.owner,context=p.context,
                                     budget=1024,shape=BASE,mode=mode)
            self.assertEqual(r.stop,"stale_law")
            self.assertEqual(r.issue_work,0)
            self.assertIsNone(r.result)


if __name__=="__main__":
    unittest.main()

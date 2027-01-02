"""Hard cap and exact pooled-stage parity checks with pinned HKB core."""
import os
import unittest
from pathlib import Path
from dataclasses import replace

try:
    from .benchmark_pooled_allocation import (
        Allocation, GRID, BY_NAME, Mode, load_actual, make_case, common_probe,
        allocated_stage, execute, pipeline_pooled, quality, semantic, features,
        run, STATIC, LEARNED,
    )
except ImportError:
    from benchmark_pooled_allocation import (
        Allocation, GRID, BY_NAME, Mode, load_actual, make_case, common_probe,
        allocated_stage, execute, pipeline_pooled, quality, semantic, features,
        run, STATIC, LEARNED,
    )


class BoundaryTests(unittest.TestCase):
    def test_integer_monotone_boundaries(self):
        for cap in range(0, 1000):
            for a in GRID:
                e,v=a.boundaries(cap)
                self.assertTrue(0<=e<=v<=cap)
                self.assertIs(type(e),int)
                self.assertIs(type(v),int)
        with self.assertRaises(ValueError):
            Allocation("bad",600,500)
        with self.assertRaises(ValueError):
            Allocation("bad",0,1001)
        with self.assertRaises(ValueError):
            BY_NAME["thirds"].boundaries(True)
        self.assertEqual(BY_NAME["thirds"].boundaries(8),(2,4))


CORE=os.environ.get("GOA_HKB_CORE_PATH","")


@unittest.skipUnless(CORE and Path(CORE).is_file(),"pinned HKB U15 core not supplied")
class ActualAllocationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_actual(CORE)

    def test_exact_thirds_parity_and_hard_cap(self):
        for family in ("chain","parallel","guarded","conflict","head_mismatch"):
            case=make_case(self.h,74001,0,family)
            for mode in Mode:
                for cap in (0,1,8,96,192,384,768,1536):
                    old,v=pipeline_pooled.pooled_stage(case.world,case.owner,"C",case.query,case.rules,mode,cap,audit_rules=bool(case.rules))
                    got,view,r=allocated_stage(case.world,case.owner,"C",case.query,case.rules,mode,cap,BY_NAME["thirds"],audit_rules=bool(case.rules))
                    self.assertEqual((got,view),(old,v))
                    self.assertLessEqual(r.total,cap)

    def test_cumulative_allocations_never_exceed_work(self):
        for family in ("parallel","large_branch","guard_false","source_replica"):
            case=make_case(self.h,74003,1,family)
            for mode in (Mode.STRUCTURAL,Mode.DEEP):
                for cap in (96,192,384,768,1536):
                    for allocation in GRID:
                        stage,r=execute(case,mode,cap,allocation)
                        self.assertEqual(r.total,stage.measured)
                        self.assertLessEqual(r.extraction_work,r.extraction_boundary)
                        self.assertLessEqual(r.extraction_work+r.verification_work,r.verification_cumulative_boundary)
                        self.assertLessEqual(r.total,cap)
                        if not r.verification_ok:
                            self.assertEqual(r.proof_work,0)
                        status,vals,final=semantic(case,stage)
                        if final and status in {"fact","derived","unknown"}:
                            self.assertEqual(quality(case,stage),1.)

    def test_features_do_not_consult_expected_answer(self):
        case=make_case(self.h,74011,2,"chain")
        direct=common_probe(case)
        rem=case.budget-direct.measured
        x=features(case,Mode.DEEP,rem,direct,direct)
        altered=replace(case,expected=("refused",("invented",)))
        self.assertEqual(x,features(altered,Mode.DEEP,rem,direct,direct))
        self.assertEqual(x,features(replace(case,world=None),Mode.DEEP,rem,direct,direct))

    def test_full_controls_and_gate_contract(self):
        result=run(self.h)
        self.assertEqual(result["thirds_exact_parity"],256)
        self.assertEqual(result["protocol"]["held_queries"],72)
        self.assertEqual(set(result["gate"]),set(LEARNED))
        for split in ("gate_controls","held_diagnostic"):
            direct_work={r["direct_work"] for r in result[split].values()}
            self.assertEqual(len(direct_work),1)
            for r in result[split].values():
                self.assertEqual(r["unsafe"],0)
                self.assertEqual(r["cap_violations"],0)
                self.assertEqual(r["allocation_boundary_violations"],0)
                self.assertEqual(r["direct_nonfast"],0)
                self.assertEqual(r["work"],r["direct_work"]+r["extraction_work"]+r["verification_work"]+r["proof_work"])
        if not any(a["admitted"] for a in result["gate"].values()):
            self.assertIn(result["selected_policy"],STATIC)
        self.assertEqual(result["held_oracle_diagnostic"]["unsafe_attempts"],0)


if __name__=="__main__":
    unittest.main()
